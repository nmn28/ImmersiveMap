// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
import ImageIO
import Metal
import MetalKit
import simd

enum SkinnedGLBLoadError: Error, Equatable {
    case invalidHeader
    case missingJSONChunk
    case invalidJSON
    case emptyScene
    case invalidAccessor(Int)
    case invalidBufferView(Int)
    case missingBufferData(Int)
    case meshoptDecodeFailed(String)
    case bufferAllocationFailed
}

/// Binary glTF 2.0 (`.glb`) loader producing GPU-ready skinned `SceneModelMesh`
/// assets using the 56-byte interleaved vertex layout shared with
/// `SceneModelPipeline` (`SkinnedSceneModelVertexIn` in `SceneModel.metal`).
enum SkinnedGLBLoader {
    /// Canonical 56-byte interleaved vertex layout shared with `SceneModelPipeline`
    /// and pinned by `SceneModelGPUStructLayoutTests`:
    /// position float3 @0, normal float3 @12, uv float2 @24,
    /// joints ushort4 @32, weights float4 @40, stride 56, buffer 0.
    static let vertexStride = 56
    static let normalOffset = 12
    static let uvOffset = 24
    static let jointsOffset = 32
    static let weightsOffset = 40

    /// Packed 56-byte vertex mirror of `SkinnedSceneModelVertexIn`.
    /// Uses scalar fields rather than `SIMD3`/`SIMD4` so Swift inserts no
    /// 16-byte alignment padding between attributes.
    struct Vertex {
        var px: Float
        var py: Float
        var pz: Float
        var nx: Float
        var ny: Float
        var nz: Float
        var u: Float
        var v: Float
        var j0: UInt16
        var j1: UInt16
        var j2: UInt16
        var j3: UInt16
        var w0: Float
        var w1: Float
        var w2: Float
        var w3: Float
    }

    private static let glbMagic: UInt32 = 0x46546C67 // "glTF"
    private static let glbVersion: UInt32 = 2
    private static let chunkTypeJSON: UInt32 = 0x4E4F534A // "JSON"
    private static let chunkTypeBIN: UInt32 = 0x004E4942  // "BIN\0"

    static func load(url: URL, device: MTLDevice) throws -> SceneModelMesh {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw SceneModelAssetLoadError.unreadableAsset(url)
        }
        return try load(data: data, device: device)
    }

    static func load(data: Data, device: MTLDevice) throws -> SceneModelMesh {
        let (jsonData, binChunk) = try parseGLBChunks(data: data)

        let document: GLTFDocument
        do {
            document = try JSONDecoder().decode(GLTFDocument.self, from: jsonData)
        } catch {
            throw SkinnedGLBLoadError.invalidJSON
        }

        let buffers = try resolveBuffers(document: document, binChunk: binChunk)
        let bufferViewsData = try resolveBufferViews(document: document, buffers: buffers)
        let instances = collectMeshInstances(document: document)
        guard instances.isEmpty == false else {
            throw SkinnedGLBLoadError.emptyScene
        }

        let textureLoader = MTKTextureLoader(device: device)
        var textureCacheByImageIndex: [Int: MTLTexture] = [:]
        var primitives: [SceneModelMesh.SkinnedPrimitive] = []
        var boundsMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var boundsMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var totalCostBytes = 0
        var jointCount = document.skins?.first?.joints.count ?? 0

        for instance in instances {
            guard let meshes = document.meshes, meshes.indices.contains(instance.meshIndex) else {
                continue
            }
            if let skinIndex = instance.skinIndex,
               let skins = document.skins,
               skins.indices.contains(skinIndex) {
                jointCount = max(jointCount, skins[skinIndex].joints.count)
            }
            let gltfMesh = meshes[instance.meshIndex]
            for primitive in gltfMesh.primitives {
                // Only triangles (default mode 4) are rendered.
                let mode = primitive.mode ?? 4
                guard mode == 4 else { continue }
                guard let positionAccessorIndex = primitive.attributes["POSITION"] else { continue }

                let positions = try readVec3Float(accessorIndex: positionAccessorIndex,
                                                  document: document,
                                                  bufferViews: bufferViewsData)
                let vertexCount = positions.count
                guard vertexCount > 0 else { continue }

                let indexData = try readIndices(accessorIndex: primitive.indices,
                                                vertexCount: vertexCount,
                                                document: document,
                                                bufferViews: bufferViewsData)
                guard indexData.count > 0 else { continue }

                let normals: [SIMD3<Float>]
                if let normalAccessorIndex = primitive.attributes["NORMAL"] {
                    normals = try readVec3Float(accessorIndex: normalAccessorIndex,
                                                document: document,
                                                bufferViews: bufferViewsData)
                } else {
                    normals = generateNormals(positions: positions, indices: indexData.asUInt32)
                }

                let baseColorTexInfo: GLTFTextureInfo? = {
                    guard let matIdx = primitive.material,
                          let materials = document.materials,
                          materials.indices.contains(matIdx) else { return nil }
                    return materials[matIdx].pbrMetallicRoughness?.baseColorTexture
                }()
                let texCoordChannel = baseColorTexInfo?.extensions?.khrTextureTransform?.texCoord
                    ?? baseColorTexInfo?.texCoord
                    ?? 0
                let uvAttrKey = "TEXCOORD_\(texCoordChannel)"
                let rawUvs: [SIMD2<Float>]
                if let uvAccessorIndex = primitive.attributes[uvAttrKey] ?? primitive.attributes["TEXCOORD_0"] {
                    rawUvs = try readVec2Float(accessorIndex: uvAccessorIndex,
                                               document: document,
                                               bufferViews: bufferViewsData)
                } else {
                    rawUvs = Array(repeating: SIMD2<Float>(0, 0), count: vertexCount)
                }
                let uvs: [SIMD2<Float>]
                if let tr = baseColorTexInfo?.extensions?.khrTextureTransform {
                    let ox = tr.offset?.first ?? 0
                    let oy = (tr.offset?.count ?? 0) > 1 ? tr.offset![1] : 0
                    let sx = tr.scale?.first ?? 1
                    let sy = (tr.scale?.count ?? 0) > 1 ? tr.scale![1] : 1
                    let rot = tr.rotation ?? 0
                    let c = cos(rot)
                    let s = sin(rot)
                    uvs = rawUvs.map { uv in
                        let su = uv.x * sx
                        let sv = uv.y * sy
                        return SIMD2<Float>(c * su + s * sv + ox, -s * su + c * sv + oy)
                    }
                } else {
                    uvs = rawUvs
                }

                let hasSkinAttributes = primitive.attributes["JOINTS_0"] != nil
                    && primitive.attributes["WEIGHTS_0"] != nil
                let joints: [SIMD4<UInt16>]
                let weights: [SIMD4<Float>]
                if hasSkinAttributes,
                   let jointsIndex = primitive.attributes["JOINTS_0"],
                   let weightsIndex = primitive.attributes["WEIGHTS_0"] {
                    joints = try readJoints(accessorIndex: jointsIndex,
                                            document: document,
                                            bufferViews: bufferViewsData)
                    weights = try readWeights(accessorIndex: weightsIndex,
                                              document: document,
                                              bufferViews: bufferViewsData)
                } else {
                    joints = Array(repeating: SIMD4<UInt16>(0, 0, 0, 0), count: vertexCount)
                    weights = Array(repeating: SIMD4<Float>(1, 0, 0, 0), count: vertexCount)
                }

                // Per glTF 2.0 §3.7.3.1, when a node has a skin, the mesh's own node
                // transform is ignored during rendering because skinning transforms
                // vertices directly into skeleton space (the skin's inverseBindMatrices
                // already bake in any KHR_mesh_quantization dequantization transform).
                // Non-skinned primitives keep their hierarchy transform.
                let localTransform = (instance.hasSkin || hasSkinAttributes)
                    ? matrix_identity_float4x4
                    : instance.worldTransform
                // For asset-space bounds, always apply the node's worldTransform so
                // quantized skinned meshes (e.g. KHR_mesh_quantization integer coords
                // paired with a node scale/translation) report true bind-pose bounds
                // in metres instead of raw quantized integer ranges.
                let boundsTransform = instance.worldTransform

                var vertices = [Vertex]()
                vertices.reserveCapacity(vertexCount)
                for i in 0 ..< vertexCount {
                    let p = positions[i]
                    let n = i < normals.count ? normals[i] : SIMD3<Float>(0, 1, 0)
                    let uv = i < uvs.count ? uvs[i] : SIMD2<Float>(0, 0)
                    let j = i < joints.count ? joints[i] : SIMD4<UInt16>(0, 0, 0, 0)
                    let w = i < weights.count ? weights[i] : SIMD4<Float>(1, 0, 0, 0)
                    vertices.append(Vertex(px: p.x, py: p.y, pz: p.z,
                                           nx: n.x, ny: n.y, nz: n.z,
                                           u: uv.x, v: uv.y,
                                           j0: j.x, j1: j.y, j2: j.z, j3: j.w,
                                           w0: w.x, w1: w.y, w2: w.z, w3: w.w))

                    let transformedPos = (boundsTransform * SIMD4<Float>(p, 1)).xyz
                    boundsMin = simd_min(boundsMin, transformedPos)
                    boundsMax = simd_max(boundsMax, transformedPos)
                }

                let vertexByteLength = vertices.count * MemoryLayout<Vertex>.stride
                guard let vertexBuffer = vertices.withUnsafeBytes({ raw in
                    device.makeBuffer(bytes: raw.baseAddress!,
                                      length: vertexByteLength,
                                      options: .storageModeShared)
                }) else {
                    throw SkinnedGLBLoadError.bufferAllocationFailed
                }

                let indexBuffer = try indexData.makeMetalBuffer(device: device)

                let material = makeMaterial(materialIndex: primitive.material,
                                            document: document,
                                            bufferViews: bufferViewsData,
                                            textureLoader: textureLoader,
                                            textureCache: &textureCacheByImageIndex)

                totalCostBytes += vertexBuffer.length + indexBuffer.length
                primitives.append(SceneModelMesh.SkinnedPrimitive(vertexBuffer: vertexBuffer,
                                                                  indexBuffer: indexBuffer,
                                                                  indexCount: indexData.count,
                                                                  indexType: indexData.indexType,
                                                                  primitiveType: .triangle,
                                                                  localTransform: localTransform,
                                                                  material: material,
                                                                  vertexCount: vertexCount))
            }
        }

        guard primitives.isEmpty == false else {
            throw SkinnedGLBLoadError.emptyScene
        }

        for texture in textureCacheByImageIndex.values {
            totalCostBytes += texture.allocatedSize
        }

        return SceneModelMesh(meshes: [],
                              skinnedPrimitives: primitives,
                              localTransforms: [],
                              materials: [],
                              localBounds: SceneModelMesh.Bounds(minimum: boundsMin, maximum: boundsMax),
                              costInBytes: totalCostBytes,
                              jointCount: jointCount)
    }

    // MARK: - GLB Chunk Parsing

    private static func parseGLBChunks(data: Data) throws -> (json: Data, bin: Data?) {
        guard data.count >= 12 else {
            throw SkinnedGLBLoadError.invalidHeader
        }
        let magic = readUInt32LE(data, offset: 0)
        let version = readUInt32LE(data, offset: 4)
        let totalLength = Int(readUInt32LE(data, offset: 8))
        guard magic == glbMagic, version == glbVersion, totalLength >= 12, totalLength <= data.count else {
            throw SkinnedGLBLoadError.invalidHeader
        }

        var offset = 12
        var jsonChunk: Data?
        var binChunk: Data?

        while offset + 8 <= totalLength {
            let chunkLength = Int(readUInt32LE(data, offset: offset))
            let chunkType = readUInt32LE(data, offset: offset + 4)
            offset += 8
            guard chunkLength >= 0, offset + chunkLength <= totalLength else {
                throw SkinnedGLBLoadError.invalidHeader
            }
            let slice = data.subdata(in: offset ..< (offset + chunkLength))
            switch chunkType {
            case chunkTypeJSON where jsonChunk == nil:
                jsonChunk = slice
            case chunkTypeBIN where binChunk == nil:
                binChunk = slice
            default:
                break
            }
            offset += chunkLength
        }

        guard let jsonData = jsonChunk else {
            throw SkinnedGLBLoadError.missingJSONChunk
        }
        return (jsonData, binChunk)
    }

    private static func resolveBuffers(document: GLTFDocument, binChunk: Data?) throws -> [Data?] {
        guard let gltfBuffers = document.buffers, gltfBuffers.isEmpty == false else {
            return binChunk.map { [$0] } ?? []
        }
        var result: [Data?] = []
        result.reserveCapacity(gltfBuffers.count)
        for (index, buffer) in gltfBuffers.enumerated() {
            if let uri = buffer.uri {
                if let decoded = decodeDataURI(uri) {
                    result.append(decoded)
                } else {
                    throw SkinnedGLBLoadError.missingBufferData(index)
                }
            } else if buffer.extensions?.extMeshoptCompression?.fallback == true {
                // EXT_meshopt_compression fallback placeholder buffer (no URI, no BIN chunk).
                result.append(nil)
            } else if index == 0, let binChunk {
                result.append(binChunk)
            } else {
                // Unbacked fallback placeholder buffer (valid when referenced views use EXT_meshopt_compression).
                result.append(nil)
            }
        }
        return result
    }

    private static func resolveBufferViews(document: GLTFDocument, buffers: [Data?]) throws -> [Data?] {
        guard let gltfViews = document.bufferViews, gltfViews.isEmpty == false else {
            return []
        }
        var result: [Data?] = []
        result.reserveCapacity(gltfViews.count)
        for (bvIndex, view) in gltfViews.enumerated() {
            if let ext = view.extensions?.extMeshoptCompression {
                let srcBufferIndex = ext.buffer ?? 0
                guard buffers.indices.contains(srcBufferIndex), let srcBuffer = buffers[srcBufferIndex] else {
                    throw SkinnedGLBLoadError.missingBufferData(srcBufferIndex)
                }
                let start = ext.byteOffset ?? 0
                let end = start + ext.byteLength
                guard start >= 0, ext.byteLength >= 0, end <= srcBuffer.count else {
                    throw SkinnedGLBLoadError.invalidBufferView(bvIndex)
                }
                let encodedSlice = srcBuffer.subdata(in: start ..< end)
                do {
                    let decoded = try MeshoptDecoder.decodeGLTFBuffer(
                        count: ext.count,
                        byteStride: ext.byteStride,
                        encoded: encodedSlice,
                        mode: ext.mode,
                        filter: ext.filter
                    )
                    result.append(decoded)
                } catch {
                    throw SkinnedGLBLoadError.meshoptDecodeFailed("bufferView \(bvIndex): \(error)")
                }
            } else if buffers.indices.contains(view.buffer), let srcBuffer = buffers[view.buffer] {
                let start = view.byteOffset ?? 0
                let end = start + view.byteLength
                guard start >= 0, view.byteLength >= 0, end <= srcBuffer.count else {
                    throw SkinnedGLBLoadError.invalidBufferView(bvIndex)
                }
                result.append(srcBuffer.subdata(in: start ..< end))
            } else {
                result.append(nil)
            }
        }
        return result
    }

    private static func decodeDataURI(_ uri: String) -> Data? {
        guard uri.hasPrefix("data:"),
              let commaIndex = uri.firstIndex(of: ",") else {
            return nil
        }
        let header = uri[..<commaIndex]
        let payload = String(uri[uri.index(after: commaIndex)...])
        if header.contains(";base64") {
            return Data(base64Encoded: payload, options: .ignoreUnknownCharacters)
        }
        return payload.removingPercentEncoding?.data(using: .utf8)
    }

    // MARK: - Scene Hierarchy

    private struct MeshInstance {
        let meshIndex: Int
        let skinIndex: Int?
        let worldTransform: matrix_float4x4

        var hasSkin: Bool { skinIndex != nil }
    }

    private static func collectMeshInstances(document: GLTFDocument) -> [MeshInstance] {
        guard let nodes = document.nodes, nodes.isEmpty == false else {
            // Bare glTF with meshes and no node graph: emit all meshes at identity.
            let count = document.meshes?.count ?? 0
            let defaultSkin = (document.skins?.isEmpty == false) ? 0 : nil
            return (0 ..< count).map {
                MeshInstance(meshIndex: $0, skinIndex: defaultSkin, worldTransform: matrix_identity_float4x4)
            }
        }

        var rootIndices: [Int] = []
        if let scenes = document.scenes, scenes.isEmpty == false {
            let sceneIndex = document.scene ?? 0
            if scenes.indices.contains(sceneIndex), let sceneNodes = scenes[sceneIndex].nodes {
                rootIndices = sceneNodes
            }
        }
        if rootIndices.isEmpty {
            // Fall back to nodes that are not referenced as children of any other node.
            var childSet = Set<Int>()
            for node in nodes {
                if let children = node.children {
                    childSet.formUnion(children)
                }
            }
            rootIndices = nodes.indices.filter { childSet.contains($0) == false }
            if rootIndices.isEmpty {
                rootIndices = Array(nodes.indices)
            }
        }

        var instances: [MeshInstance] = []
        var visited = Set<Int>()

        func walk(nodeIndex: Int, parentTransform: matrix_float4x4) {
            guard nodes.indices.contains(nodeIndex), visited.insert(nodeIndex).inserted else {
                return
            }
            let node = nodes[nodeIndex]
            let worldTransform = parentTransform * nodeLocalMatrix(node)
            if let meshIndex = node.mesh {
                instances.append(MeshInstance(meshIndex: meshIndex,
                                              skinIndex: node.skin,
                                              worldTransform: worldTransform))
            }
            if let children = node.children {
                for childIndex in children {
                    walk(nodeIndex: childIndex, parentTransform: worldTransform)
                }
            }
        }

        for root in rootIndices {
            walk(nodeIndex: root, parentTransform: matrix_identity_float4x4)
        }
        return instances
    }

    private static func nodeLocalMatrix(_ node: GLTFNode) -> matrix_float4x4 {
        if let m = node.matrix, m.count == 16 {
            return matrix_float4x4(columns: (
                SIMD4<Float>(m[0], m[1], m[2], m[3]),
                SIMD4<Float>(m[4], m[5], m[6], m[7]),
                SIMD4<Float>(m[8], m[9], m[10], m[11]),
                SIMD4<Float>(m[12], m[13], m[14], m[15])
            ))
        }
        var transform = matrix_identity_float4x4
        if let t = node.translation, t.count == 3 {
            transform = transform * Matrix.translationMatrix(x: t[0], y: t[1], z: t[2])
        }
        if let r = node.rotation, r.count == 4 {
            let quat = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3])
            transform = transform * matrix_float4x4(quat)
        }
        if let s = node.scale, s.count == 3 {
            transform = transform * Matrix.scaleMatrix(sx: s[0], sy: s[1], sz: s[2])
        }
        return transform
    }

    // MARK: - Accessor Decoding

    private struct ResolvedAccessor {
        let accessor: GLTFAccessor
        let data: Data
        let baseOffset: Int
        let stride: Int
    }

    private static func resolveAccessor(_ index: Int,
                                        document: GLTFDocument,
                                        bufferViews: [Data?]) throws -> ResolvedAccessor? {
        guard let accessors = document.accessors, accessors.indices.contains(index) else {
            throw SkinnedGLBLoadError.invalidAccessor(index)
        }
        let accessor = accessors[index]
        guard let bufferViewIndex = accessor.bufferView else {
            return nil
        }
        guard let gltfBufferViews = document.bufferViews,
              gltfBufferViews.indices.contains(bufferViewIndex),
              bufferViews.indices.contains(bufferViewIndex) else {
            throw SkinnedGLBLoadError.invalidBufferView(bufferViewIndex)
        }
        let view = gltfBufferViews[bufferViewIndex]
        guard let data = bufferViews[bufferViewIndex] else {
            throw SkinnedGLBLoadError.missingBufferData(view.buffer)
        }
        let baseOffset = accessor.byteOffset ?? 0
        let elementBytes = componentByteSize(accessor.componentType) * componentCount(accessor.type)
        guard elementBytes > 0 else {
            throw SkinnedGLBLoadError.invalidAccessor(index)
        }
        let stride = view.byteStride ?? elementBytes
        let requiredEnd = accessor.count > 0
            ? baseOffset + (accessor.count - 1) * stride + elementBytes
            : baseOffset
        guard baseOffset >= 0, stride >= elementBytes, requiredEnd <= data.count else {
            throw SkinnedGLBLoadError.invalidAccessor(index)
        }
        return ResolvedAccessor(accessor: accessor, data: data, baseOffset: baseOffset, stride: stride)
    }

    @inline(__always)
    private static func readComponentAsFloat(_ raw: UnsafeRawBufferPointer,
                                             offset: Int,
                                             componentType: Int,
                                             normalized: Bool) -> Float {
        switch componentType {
        case 5126: // FLOAT
            return raw.loadUnaligned(fromByteOffset: offset, as: Float.self)
        case 5120: // BYTE
            let v = Float(raw.loadUnaligned(fromByteOffset: offset, as: Int8.self))
            return normalized ? max(v / 127.0, -1.0) : v
        case 5121: // UNSIGNED_BYTE
            let v = Float(raw.loadUnaligned(fromByteOffset: offset, as: UInt8.self))
            return normalized ? v / 255.0 : v
        case 5122: // SHORT
            let v = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: Int16.self)))
            return normalized ? max(v / 32767.0, -1.0) : v
        case 5123: // UNSIGNED_SHORT
            let v = Float(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)))
            return normalized ? v / 65535.0 : v
        case 5125: // UNSIGNED_INT
            return Float(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)))
        default:
            return 0
        }
    }

    private static func readVec3Float(accessorIndex: Int,
                                      document: GLTFDocument,
                                      bufferViews: [Data?]) throws -> [SIMD3<Float>] {
        guard let resolved = try resolveAccessor(accessorIndex, document: document, bufferViews: bufferViews) else {
            let count = document.accessors?[accessorIndex].count ?? 0
            return Array(repeating: .zero, count: count)
        }
        let compSize = componentByteSize(resolved.accessor.componentType)
        guard resolved.accessor.type == "VEC3", compSize > 0 else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        let normalized = resolved.accessor.normalized ?? false
        let componentType = resolved.accessor.componentType
        let count = resolved.accessor.count
        var output: [SIMD3<Float>] = []
        output.reserveCapacity(count)
        resolved.data.withUnsafeBytes { raw in
            for i in 0 ..< count {
                let offset = resolved.baseOffset + i * resolved.stride
                let x = readComponentAsFloat(raw, offset: offset, componentType: componentType, normalized: normalized)
                let y = readComponentAsFloat(raw, offset: offset + compSize, componentType: componentType, normalized: normalized)
                let z = readComponentAsFloat(raw, offset: offset + 2 * compSize, componentType: componentType, normalized: normalized)
                output.append(SIMD3<Float>(x, y, z))
            }
        }
        return output
    }

    private static func readVec2Float(accessorIndex: Int,
                                      document: GLTFDocument,
                                      bufferViews: [Data?]) throws -> [SIMD2<Float>] {
        guard let resolved = try resolveAccessor(accessorIndex, document: document, bufferViews: bufferViews) else {
            let count = document.accessors?[accessorIndex].count ?? 0
            return Array(repeating: .zero, count: count)
        }
        let compSize = componentByteSize(resolved.accessor.componentType)
        guard resolved.accessor.type == "VEC2", compSize > 0 else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        let normalized = resolved.accessor.normalized ?? false
        let componentType = resolved.accessor.componentType
        let count = resolved.accessor.count
        var output: [SIMD2<Float>] = []
        output.reserveCapacity(count)
        resolved.data.withUnsafeBytes { raw in
            for i in 0 ..< count {
                let offset = resolved.baseOffset + i * resolved.stride
                let u = readComponentAsFloat(raw, offset: offset, componentType: componentType, normalized: normalized)
                let v = readComponentAsFloat(raw, offset: offset + compSize, componentType: componentType, normalized: normalized)
                output.append(SIMD2<Float>(u, v))
            }
        }
        return output
    }

    private static func readJoints(accessorIndex: Int,
                                   document: GLTFDocument,
                                   bufferViews: [Data?]) throws -> [SIMD4<UInt16>] {
        guard let resolved = try resolveAccessor(accessorIndex, document: document, bufferViews: bufferViews) else {
            let count = document.accessors?[accessorIndex].count ?? 0
            return Array(repeating: SIMD4<UInt16>(0, 0, 0, 0), count: count)
        }
        guard resolved.accessor.type == "VEC4" else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        let count = resolved.accessor.count
        var output: [SIMD4<UInt16>] = []
        output.reserveCapacity(count)
        resolved.data.withUnsafeBytes { raw in
            switch resolved.accessor.componentType {
            case 5121: // UNSIGNED_BYTE
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    let j0 = UInt16(raw.loadUnaligned(fromByteOffset: offset, as: UInt8.self))
                    let j1 = UInt16(raw.loadUnaligned(fromByteOffset: offset + 1, as: UInt8.self))
                    let j2 = UInt16(raw.loadUnaligned(fromByteOffset: offset + 2, as: UInt8.self))
                    let j3 = UInt16(raw.loadUnaligned(fromByteOffset: offset + 3, as: UInt8.self))
                    output.append(SIMD4<UInt16>(j0, j1, j2, j3))
                }
            case 5123: // UNSIGNED_SHORT
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    let j0 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self))
                    let j1 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset + 2, as: UInt16.self))
                    let j2 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset + 4, as: UInt16.self))
                    let j3 = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: offset + 6, as: UInt16.self))
                    output.append(SIMD4<UInt16>(j0, j1, j2, j3))
                }
            default:
                break
            }
        }
        guard output.count == count else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        return output
    }

    private static func readWeights(accessorIndex: Int,
                                    document: GLTFDocument,
                                    bufferViews: [Data?]) throws -> [SIMD4<Float>] {
        guard let resolved = try resolveAccessor(accessorIndex, document: document, bufferViews: bufferViews) else {
            let count = document.accessors?[accessorIndex].count ?? 0
            return Array(repeating: SIMD4<Float>(1, 0, 0, 0), count: count)
        }
        guard resolved.accessor.type == "VEC4" else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        let count = resolved.accessor.count
        var output: [SIMD4<Float>] = []
        output.reserveCapacity(count)
        resolved.data.withUnsafeBytes { raw in
            switch resolved.accessor.componentType {
            case 5126: // FLOAT
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    let w = SIMD4<Float>(
                        raw.loadUnaligned(fromByteOffset: offset, as: Float.self),
                        raw.loadUnaligned(fromByteOffset: offset + 4, as: Float.self),
                        raw.loadUnaligned(fromByteOffset: offset + 8, as: Float.self),
                        raw.loadUnaligned(fromByteOffset: offset + 12, as: Float.self)
                    )
                    output.append(normalizeWeights(w))
                }
            case 5121: // UNSIGNED_BYTE (normalized)
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    let w = SIMD4<Float>(
                        Float(raw.loadUnaligned(fromByteOffset: offset, as: UInt8.self)) / 255.0,
                        Float(raw.loadUnaligned(fromByteOffset: offset + 1, as: UInt8.self)) / 255.0,
                        Float(raw.loadUnaligned(fromByteOffset: offset + 2, as: UInt8.self)) / 255.0,
                        Float(raw.loadUnaligned(fromByteOffset: offset + 3, as: UInt8.self)) / 255.0
                    )
                    output.append(normalizeWeights(w))
                }
            case 5123: // UNSIGNED_SHORT (normalized)
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    let w = SIMD4<Float>(
                        Float(raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)) / 65535.0,
                        Float(raw.loadUnaligned(fromByteOffset: offset + 2, as: UInt16.self)) / 65535.0,
                        Float(raw.loadUnaligned(fromByteOffset: offset + 4, as: UInt16.self)) / 65535.0,
                        Float(raw.loadUnaligned(fromByteOffset: offset + 6, as: UInt16.self)) / 65535.0
                    )
                    output.append(normalizeWeights(w))
                }
            default:
                break
            }
        }
        guard output.count == count else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        return output
    }

    private static func normalizeWeights(_ w: SIMD4<Float>) -> SIMD4<Float> {
        let sum = w.x + w.y + w.z + w.w
        if sum > 1e-6 {
            return w / sum
        }
        return SIMD4<Float>(1, 0, 0, 0)
    }

    private enum IndexStorage {
        case uint16([UInt16])
        case uint32([UInt32])

        var count: Int {
            switch self {
            case .uint16(let values): return values.count
            case .uint32(let values): return values.count
            }
        }

        var indexType: MTLIndexType {
            switch self {
            case .uint16: return .uint16
            case .uint32: return .uint32
            }
        }

        var asUInt32: [UInt32] {
            switch self {
            case .uint16(let values): return values.map(UInt32.init)
            case .uint32(let values): return values
            }
        }

        func makeMetalBuffer(device: MTLDevice) throws -> MTLBuffer {
            switch self {
            case .uint16(let values):
                let length = values.count * MemoryLayout<UInt16>.stride
                guard let buffer = values.withUnsafeBytes({ raw in
                    device.makeBuffer(bytes: raw.baseAddress!, length: length, options: .storageModeShared)
                }) else {
                    throw SkinnedGLBLoadError.bufferAllocationFailed
                }
                return buffer
            case .uint32(let values):
                let length = values.count * MemoryLayout<UInt32>.stride
                guard let buffer = values.withUnsafeBytes({ raw in
                    device.makeBuffer(bytes: raw.baseAddress!, length: length, options: .storageModeShared)
                }) else {
                    throw SkinnedGLBLoadError.bufferAllocationFailed
                }
                return buffer
            }
        }
    }

    private static func readIndices(accessorIndex: Int?,
                                    vertexCount: Int,
                                    document: GLTFDocument,
                                    bufferViews: [Data?]) throws -> IndexStorage {
        guard let accessorIndex else {
            if vertexCount <= Int(UInt16.max) {
                return .uint16((0 ..< vertexCount).map(UInt16.init))
            }
            return .uint32((0 ..< vertexCount).map(UInt32.init))
        }
        guard let resolved = try resolveAccessor(accessorIndex, document: document, bufferViews: bufferViews) else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        guard resolved.accessor.type == "SCALAR" else {
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
        let count = resolved.accessor.count
        switch resolved.accessor.componentType {
        case 5121: // UNSIGNED_BYTE -> widen to UInt16 for Metal
            var indices: [UInt16] = []
            indices.reserveCapacity(count)
            resolved.data.withUnsafeBytes { raw in
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    indices.append(UInt16(raw.loadUnaligned(fromByteOffset: offset, as: UInt8.self)))
                }
            }
            return .uint16(indices)
        case 5123: // UNSIGNED_SHORT
            var indices: [UInt16] = []
            indices.reserveCapacity(count)
            resolved.data.withUnsafeBytes { raw in
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    indices.append(raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self))
                }
            }
            return .uint16(indices)
        case 5125: // UNSIGNED_INT
            var indices: [UInt32] = []
            indices.reserveCapacity(count)
            resolved.data.withUnsafeBytes { raw in
                for i in 0 ..< count {
                    let offset = resolved.baseOffset + i * resolved.stride
                    indices.append(raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
                }
            }
            return .uint32(indices)
        default:
            throw SkinnedGLBLoadError.invalidAccessor(accessorIndex)
        }
    }

    private static func generateNormals(positions: [SIMD3<Float>], indices: [UInt32]) -> [SIMD3<Float>] {
        var accumulated = Array(repeating: SIMD3<Float>.zero, count: positions.count)
        let triangleCount = indices.count / 3
        for t in 0 ..< triangleCount {
            let i0 = Int(indices[t * 3])
            let i1 = Int(indices[t * 3 + 1])
            let i2 = Int(indices[t * 3 + 2])
            guard i0 < positions.count, i1 < positions.count, i2 < positions.count else { continue }
            let e1 = positions[i1] - positions[i0]
            let e2 = positions[i2] - positions[i0]
            let faceNormal = simd_cross(e1, e2)
            accumulated[i0] += faceNormal
            accumulated[i1] += faceNormal
            accumulated[i2] += faceNormal
        }
        return accumulated.map { n in
            let len = simd_length(n)
            return len > 1e-6 ? n / len : SIMD3<Float>(0, 1, 0)
        }
    }

    // MARK: - Materials & Embedded Textures

    private static func makeMaterial(materialIndex: Int?,
                                     document: GLTFDocument,
                                     bufferViews: [Data?],
                                     textureLoader: MTKTextureLoader,
                                     textureCache: inout [Int: MTLTexture]) -> SceneModelMesh.SubmeshMaterial {
        let white = SIMD4<Float>(1, 1, 1, 1)
        guard let materialIndex,
              let materials = document.materials,
              materials.indices.contains(materialIndex) else {
            return SceneModelMesh.SubmeshMaterial(baseColorTexture: nil, baseColor: white)
        }
        let material = materials[materialIndex]
        let pbr = material.pbrMetallicRoughness
        let baseColor: SIMD4<Float>
        if let factor = pbr?.baseColorFactor, factor.count == 4 {
            baseColor = SIMD4<Float>(factor[0], factor[1], factor[2], factor[3])
        } else {
            baseColor = white
        }
        let isDoubleSided = material.doubleSided ?? false

        var baseColorTexture: MTLTexture?
        if let texInfo = pbr?.baseColorTexture,
           let textures = document.textures,
           textures.indices.contains(texInfo.index),
           let imageIndex = textures[texInfo.index].source {
            if let cached = textureCache[imageIndex] {
                baseColorTexture = cached
            } else if let loaded = loadEmbeddedTexture(imageIndex: imageIndex,
                                                       document: document,
                                                       bufferViews: bufferViews,
                                                       textureLoader: textureLoader) {
                textureCache[imageIndex] = loaded
                baseColorTexture = loaded
            }
        }

        return SceneModelMesh.SubmeshMaterial(baseColorTexture: baseColorTexture,
                                              baseColor: baseColor,
                                              isDoubleSided: isDoubleSided)
    }

    private static func loadEmbeddedTexture(imageIndex: Int,
                                            document: GLTFDocument,
                                            bufferViews: [Data?],
                                            textureLoader: MTKTextureLoader) -> MTLTexture? {
        guard let images = document.images, images.indices.contains(imageIndex) else {
            return nil
        }
        let image = images[imageIndex]
        let imageData: Data
        if let viewIndex = image.bufferView,
           bufferViews.indices.contains(viewIndex),
           let viewData = bufferViews[viewIndex] {
            imageData = viewData
        } else if let uri = image.uri, let decoded = decodeDataURI(uri) {
            imageData = decoded
        } else {
            return nil
        }

        guard let source = CGImageSourceCreateWithData(imageData as CFData, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            return nil
        }
        // Match SceneModelAssetLoader: no sRGB decode (raw color pipeline),
        // private storage with mipmaps, top-left origin matching glTF UVs.
        let options: [MTKTextureLoader.Option: Any] = [
            .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue),
            .textureStorageMode: NSNumber(value: MTLStorageMode.private.rawValue),
            .generateMipmaps: NSNumber(value: true),
            .SRGB: NSNumber(value: false),
            .origin: MTKTextureLoader.Origin.topLeft
        ]
        return try? textureLoader.newTexture(cgImage: cgImage, options: options)
    }

    // MARK: - Helpers & Decodable glTF 2.0 Schema

    private static func readUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        data.withUnsafeBytes { raw in
            UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
        }
    }

    private static func componentByteSize(_ componentType: Int) -> Int {
        switch componentType {
        case 5120, 5121: return 1
        case 5122, 5123: return 2
        case 5125, 5126: return 4
        default: return 0
        }
    }

    private static func componentCount(_ type: String) -> Int {
        switch type {
        case "SCALAR": return 1
        case "VEC2": return 2
        case "VEC3": return 3
        case "VEC4": return 4
        case "MAT2": return 4
        case "MAT3": return 9
        case "MAT4": return 16
        default: return 0
        }
    }

    private struct GLTFDocument: Decodable {
        let scene: Int?
        let scenes: [GLTFScene]?
        let nodes: [GLTFNode]?
        let meshes: [GLTFMesh]?
        let skins: [GLTFSkin]?
        let accessors: [GLTFAccessor]?
        let bufferViews: [GLTFBufferView]?
        let buffers: [GLTFBuffer]?
        let materials: [GLTFMaterial]?
        let textures: [GLTFTexture]?
        let images: [GLTFImage]?
    }

    private struct GLTFSkin: Decodable {
        let joints: [Int]
    }

    private struct GLTFScene: Decodable {
        let nodes: [Int]?
    }

    private struct GLTFNode: Decodable {
        let mesh: Int?
        let skin: Int?
        let children: [Int]?
        let matrix: [Float]?
        let translation: [Float]?
        let rotation: [Float]?
        let scale: [Float]?
    }

    private struct GLTFMesh: Decodable {
        let primitives: [GLTFPrimitive]
    }

    private struct GLTFPrimitive: Decodable {
        let attributes: [String: Int]
        let indices: Int?
        let material: Int?
        let mode: Int?
    }

    private struct GLTFAccessor: Decodable {
        let bufferView: Int?
        let byteOffset: Int?
        let componentType: Int
        let normalized: Bool?
        let count: Int
        let type: String
    }

    private struct GLTFBufferView: Decodable {
        let buffer: Int
        let byteOffset: Int?
        let byteLength: Int
        let byteStride: Int?
        let extensions: GLTFBufferViewExtensions?
    }

    private struct GLTFBufferViewExtensions: Decodable {
        let extMeshoptCompression: GLTFMeshoptCompression?

        private enum CodingKeys: String, CodingKey {
            case extMeshoptCompression = "EXT_meshopt_compression"
        }
    }

    private struct GLTFMeshoptCompression: Decodable {
        let buffer: Int?
        let byteOffset: Int?
        let byteLength: Int
        let byteStride: Int
        let count: Int
        let mode: String
        let filter: String?
    }

    private struct GLTFBuffer: Decodable {
        let byteLength: Int
        let uri: String?
        let extensions: GLTFBufferExtensions?
    }

    private struct GLTFBufferExtensions: Decodable {
        let extMeshoptCompression: GLTFBufferMeshoptFallback?

        private enum CodingKeys: String, CodingKey {
            case extMeshoptCompression = "EXT_meshopt_compression"
        }
    }

    private struct GLTFBufferMeshoptFallback: Decodable {
        let fallback: Bool?
    }

    private struct GLTFMaterial: Decodable {
        let pbrMetallicRoughness: GLTFPBRMetallicRoughness?
        let doubleSided: Bool?
    }

    private struct GLTFPBRMetallicRoughness: Decodable {
        let baseColorFactor: [Float]?
        let baseColorTexture: GLTFTextureInfo?
    }

    private struct GLTFTextureInfo: Decodable {
        let index: Int
        let texCoord: Int?
        let extensions: GLTFTextureInfoExtensions?
    }

    private struct GLTFTextureInfoExtensions: Decodable {
        let khrTextureTransform: GLTFTextureTransform?

        private enum CodingKeys: String, CodingKey {
            case khrTextureTransform = "KHR_texture_transform"
        }
    }

    private struct GLTFTextureTransform: Decodable {
        let offset: [Float]?
        let rotation: Float?
        let scale: [Float]?
        let texCoord: Int?
    }

    private struct GLTFTexture: Decodable {
        let source: Int?
    }

    private struct GLTFImage: Decodable {
        let bufferView: Int?
        let mimeType: String?
        let uri: String?
    }
}
