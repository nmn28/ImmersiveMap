// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Foundation
import Metal
import simd

/// Renders all native Metal Endure 3D World Subsystems inside the map's existing
/// shadow caster passes (`.shadowCasters`, `.farShadowCasters`) and world pass
/// (`.buildingExtrusion` for opaque buildings & instanced props/kits/landmarks;
/// `.sceneModels` for contact shadows, 4-regime water, terrain-draped routes,
/// wildfire/AQI/smoke overlay volumes, and GPU weather).
///
/// When no `ImmersiveMapEndureController` is attached or no content has been
/// uploaded, every entry point is a zero-cost no-op with zero visual regression.
final class EndureWorldRenderSubsystem: RenderSubsystem, RenderPassAvailabilityProvider {
    let name: String = "EndureWorld"

    private struct BuildingTileGPU {
        let key: String
        let tile: Tile
        let tileLat: Double
        let tileLng: Double
        let vertexBuffer: MTLBuffer
        let opaqueIndexBuffer: MTLBuffer?
        let opaqueIndexCount: Int
        let contactIndexBuffer: MTLBuffer?
        let contactIndexCount: Int
        let buildingAnchors: [Float]
        let revision: UInt64
        let gpuBytes: Int
    }

    private struct PreparedBuildingDraw {
        let tile: BuildingTileGPU
        let tileUniform: EndureBuildingTile
        let reliefUniforms: EndureBuildingReliefUniforms
        let liftBuffer: MTLBuffer
        let reliefTexture: MTLTexture
    }

    private struct WaterTileGPU {
        let key: String
        let tile: Tile
        let originLat: Double
        let originLng: Double
        let isDynamic: Bool
        let vertexBuffer: MTLBuffer
        let indexBuffer: MTLBuffer
        let indexCount: Int
        let revision: UInt64
        let gpuBytes: Int
    }

    private struct PreparedWaterDraw {
        let water: WaterTileGPU
        let tileUniform: EndureWaterTile
        let reliefUniforms: EndureWaterReliefUniforms
        let reliefTexture: MTLTexture
    }

    private struct SharedInstancedTextureKey: Hashable {
        let width: Int
        let height: Int
        let byteCount: Int
        let hash: UInt64

        static func compute(data: Data, width: Int, height: Int) -> SharedInstancedTextureKey {
            var h: UInt64 = 0xcbf2_9ce4_8422_2325
            h ^= UInt64(width)
            h = h &* 0x0100_0000_01b3
            h ^= UInt64(height)
            h = h &* 0x0100_0000_01b3
            data.withUnsafeBytes { raw in
                for byte in raw {
                    h ^= UInt64(byte)
                    h = h &* 0x0100_0000_01b3
                }
            }
            return SharedInstancedTextureKey(width: width, height: height, byteCount: data.count, hash: h)
        }
    }

    private struct SharedInstancedTexture {
        let id: UInt32
        let texture: MTLTexture
        let byteSize: Int
        var refCount: Int
    }

    private struct InstancedAssetGPU {
        let meshId: UInt32
        let texSortId: UInt32
        let assetId: String
        let vertexBuffer: MTLBuffer
        let indexBuffer: MTLBuffer
        let indexCount: Int
        let texture: MTLTexture?
        let sharedTextureKey: SharedInstancedTextureKey?
        let revision: UInt64
        let bufferBytes: Int
        var gpuBytes: Int { bufferBytes }
    }

    private struct TilePropTileKey: Hashable {
        let z: Int
        let x: Int
        let y: Int
    }

    private struct TilePropCameraKey: Hashable {
        let z: Int
        let x: Int
        let y: Int
        let hasRelativeToGround: Bool
    }

    private struct TilePropCameraCache {
        let id: UInt32
        let tileModel: simd_float4x4
        let tileOriginWorld: SIMD3<Float>
        let tileUnitsPerMeter: Float
        let eyeLocal: SIMD3<Float>
        let pvTile: simd_float4x4
        let worldCam: EndureKitCamera
        let nearShadowCam: EndureKitCamera?
        let farShadowCam: EndureKitCamera?
        let nearLightPVTile: simd_float4x4?
        let farLightPVTile: simd_float4x4?
        let casterCullPVTile: simd_float4x4?
    }

    private struct PreparedInstancedBatch {
        let asset: InstancedAssetGPU
        let instanceBuffer: MTLBuffer
        let instanceCount: Int
        let texSortId: UInt32
        let meshId: UInt32
        let tileCamId: UInt32
        let tileCameraIndex: Int
    }

    private struct TilePropQuarterGPU {
        let count: Int
        let buffer: MTLBuffer
        let aabbMin: SIMD3<Float>
        let aabbMax: SIMD3<Float>
    }

    private struct TilePropStaticBatch {
        let tile: (z: Int, x: Int, y: Int)
        let tileLat: Double
        let tileLng: Double
        var quarterStarts: [Int]
        var quarters: [TilePropQuarterGPU?]
        var builtBatchRevision: UInt64
        var builtFootprintsSig: Int
        var builtBuildingsSig: Int
        var builtReliefSig: Int
        var totalBytes: Int {
            quarters.reduce(0) { $0 + ($1?.buffer.length ?? 0) }
        }
        var bufferCount: Int {
            quarters.reduce(0) { $0 + ($1 != nil ? 1 : 0) }
        }
        var totalInstances: Int {
            quarters.reduce(0) { $0 + ($1?.count ?? 0) }
        }
    }

    /// Triple-buffered growable `MTLBuffer` pool + cached geographic bounding sphere + optional
    /// static 4-quarter tile-prop GPU buffers (`TilePropStaticBatch`).
    private final class InstancedBatchBufferPool {
        static let ringCount = 3
        var buffers: [MTLBuffer?] = Array(repeating: nil, count: ringCount)
        var capacities: [Int] = Array(repeating: 0, count: ringCount)
        var staticTileProp: TilePropStaticBatch?
        var cachedRevision: UInt64 = 0
        var centerLat: Double = 0
        var centerLng: Double = 0
        var centerElevM: Double = 0
        var boundingRadiusMeters: Double = 0
        var halfElevSpanM: Double = 0
        var maxDrawDistanceMeters: Double = 600.0
        var hasRelativeToGround: Bool = false
        var parsedTileKey: TilePropTileKey? = nil
        var parsedTileKeyChecked: Bool = false
        var cachedAssetId: String = ""
        var cachedAssetVersion: UInt64 = 0
        var cachedLod0Asset: InstancedAssetGPU? = nil
        var cachedLod1Asset: InstancedAssetGPU? = nil

        func resolveParsedTileKey(batchKey: String) -> TilePropTileKey? {
            if !parsedTileKeyChecked {
                parsedTileKeyChecked = true
                if let t = EndureWorldRenderSubsystem.parseTilePropKey(batchKey) {
                    parsedTileKey = TilePropTileKey(z: t.z, x: t.x, y: t.y)
                }
            }
            return parsedTileKey
        }

        var totalBytes: Int {
            let ringBytes = buffers.reduce(0) { $0 + ($1?.length ?? 0) }
            return ringBytes + (staticTileProp?.totalBytes ?? 0)
        }

        var bufferCount: Int {
            let ringCount = buffers.reduce(0) { $0 + ($1 != nil ? 1 : 0) }
            return ringCount + (staticTileProp?.bufferCount ?? 0)
        }

        func updateBoundsIfNeeded(batch: EndureInstancedBatchPayload) {
            guard cachedRevision != batch.revision else { return }
            cachedRevision = batch.revision
            var minLng = Double.infinity
            var maxLng = -Double.infinity
            var minLat = Double.infinity
            var maxLat = -Double.infinity
            var minElev = Double.infinity
            var maxElev = -Double.infinity
            var maxRadiusM: Double = 8.0
            var maxDistM: Double = 0.0
            var relGround = false

            for inst in batch.instances {
                minLng = min(minLng, inst.longitude)
                maxLng = max(maxLng, inst.longitude)
                minLat = min(minLat, inst.latitude)
                maxLat = max(maxLat, inst.latitude)
                minElev = min(minElev, inst.elevationMeters)
                maxElev = max(maxElev, inst.elevationMeters)
                let scaleMax = Double(max(abs(inst.scale.x), max(abs(inst.scale.y), abs(inst.scale.z))))
                maxRadiusM = max(maxRadiusM, Double(max(inst.boundingRadiusMeters, 0.5)) * scaleMax)
                maxDistM = max(maxDistM, EndureWorldRenderSubsystem.resolvePropMaxDistanceMeters(inst))
                if inst.relativeToGround {
                    relGround = true
                }
            }

            if !minLng.isFinite {
                centerLat = 0
                centerLng = 0
                centerElevM = 0
                boundingRadiusMeters = 0
                halfElevSpanM = 0
                maxDrawDistanceMeters = 600.0
                hasRelativeToGround = false
                return
            }
            centerLng = 0.5 * (minLng + maxLng)
            centerLat = 0.5 * (minLat + maxLat)
            centerElevM = 0.5 * (minElev + maxElev)
            let padM = max(25.0, maxRadiusM)
            halfElevSpanM = 0.5 * (maxElev - minElev) + padM
            maxDrawDistanceMeters = maxDistM
            hasRelativeToGround = relGround
            if (maxLng - minLng) > 180.0 {
                boundingRadiusMeters = .infinity
            } else {
                let cosLat = max(abs(cos(centerLat * .pi / 180.0)), 0.05)
                let halfEM = 0.5 * (maxLng - minLng) * 111_320.0 * cosLat
                let halfNM = 0.5 * (maxLat - minLat) * 111_320.0
                boundingRadiusMeters = hypot(halfEM, halfNM) * 1.02 + padM
            }
        }

        func acquireBuffer(device: MTLDevice,
                           slot: Int,
                           requiredCount: Int,
                           label: String,
                           onAllocate: () -> Void) -> MTLBuffer? {
            let idx = ((slot % Self.ringCount) + Self.ringCount) % Self.ringCount
            if let existing = buffers[idx], capacities[idx] >= requiredCount {
                return existing
            }
            var nextCap = max(16, capacities[idx] > 0 ? capacities[idx] : 16)
            while nextCap < requiredCount {
                nextCap *= 2
            }
            let byteLength = nextCap * MemoryLayout<EndureInstanceRecord>.stride
            guard let buf = device.makeBuffer(length: byteLength, options: .storageModeShared) else {
                return nil
            }
            buf.label = "\(label)[\(idx)]"
            buffers[idx] = buf
            capacities[idx] = nextCap
            onAllocate()
            return buf
        }
    }

    /// Resolves an instance's effective max draw distance in metres for distance LOD &
    /// zoom prefix-thinning (`isLandmark` always resolves to `>= 4500 m`, never thinned).
    static func resolvePropMaxDistanceMeters(_ input: EndureInstanceInput) -> Double {
        if input.isLandmark {
            return max(Double(input.maxDistanceMeters), 4500.0)
        }
        if input.maxDistanceMeters > 0 {
            return Double(input.maxDistanceMeters)
        }
        return 600.0
    }

    /// Computes the zoom prefix-thinning density share in `[0, 1]` for an instanced prop
    /// batch from its `maxDrawDistanceMeters` tier (matching `instance_ranges` semantics):
    /// - Small ground scatter (`<= 160 m`): `z15.2..16.8` linearly ramps `0.30 -> 1.0` (`0` below `15.2`)
    /// - Medium props (`160..=320 m`): `z14.5..16.2` linearly ramps `0.35 -> 1.0` (`0` below `14.5`)
    /// - Trees / large props (`320..=700 m`): `z13.5..15.5` linearly ramps `0.40 -> 1.0` (`0` below `13.5`)
    /// - Landmarks (`> 700 m`): `1.0` at all zooms (never thinned).
    static func propDensityShare(maxDrawDistanceMeters: Double, zoom: Double) -> Float {
        if maxDrawDistanceMeters > 700.0 {
            return 1.0
        }
        let minZoom: Double
        let fullZoom: Double
        let minShare: Double
        if maxDrawDistanceMeters <= 160.0 {
            minZoom = 15.2
            fullZoom = 16.8
            minShare = 0.30
        } else if maxDrawDistanceMeters <= 320.0 {
            minZoom = 14.5
            fullZoom = 16.2
            minShare = 0.35
        } else {
            minZoom = 13.5
            fullZoom = 15.5
            minShare = 0.40
        }
        guard zoom >= minZoom else { return 0.0 }
        let t = min(max((zoom - minZoom) / (fullZoom - minZoom), 0.0), 1.0)
        return Float(minShare + (1.0 - minShare) * t)
    }

    /// Prefix-slices a priority-ordered instanced batch (`ceil(count * share).clamped(1...count)`).
    static func propThinnedCount(instanceCount: Int, share: Float) -> Int {
        guard instanceCount > 0, share > 0.0 else { return 0 }
        if share >= 1.0 { return instanceCount }
        let raw = Int(ceil(Double(instanceCount) * Double(share) - 1e-5))
        return min(max(raw, 1), instanceCount)
    }

    // MARK: - Step 2B Upstream Reference Tree Path Constants & Helpers

    static let tilePropMinimumZoom: Double = 14.0
    static let tilePropGroundScatterMinZoom: Double = 15.2
    static let tilePropFullDensityZoom: Double = 18.2
    static let tilePropNearDetailZoom: Double = 16.5
    static let tilePropMaximumPerTile: Int = 4000

    /// Exact upstream `tile-parse/src/trees/scatter.rs::hash(cell_x, cell_y, salt)`.
    static func treePriorityHash(x: UInt32, y: UInt32, salt: UInt32) -> UInt32 {
        var h = x &* 0x8DA6_B343
        h ^= y &* 0xD816_3841
        h ^= salt &* 0xCB1A_B31F
        h ^= h >> 16
        h = h &* 0x7FEB_352D
        h ^= h >> 15
        h = h &* 0x846C_A68B
        h ^= h >> 16
        return h
    }

    /// Deterministic priority key from quantized Web Mercator `(longitude, latitude)` at LATTICE_ZOOM=16, TILE_EXTENT=4096.
    static func treeInstancePriority(longitude: Double, latitude: Double) -> (UInt32, UInt32, UInt32) {
        let latticeScale: Double = 4096.0 * 65536.0
        let mappedSalt: UInt32 = 0x7EE5_0001
        let norm = ImmersiveMapProjection.worldMercator(
            latitude: latitude * .pi / 180.0,
            longitude: longitude * .pi / 180.0
        )
        let cx = UInt32(truncatingIfNeeded: Int64(floor(norm.x * latticeScale)))
        let cy = UInt32(truncatingIfNeeded: Int64(floor(norm.y * latticeScale)))
        let h = treePriorityHash(x: cx, y: cy, salt: mappedSalt)
        let prio = treePriorityHash(x: h, y: 0x9E37_79B9, salt: mappedSalt)
        return (prio, cx, cy)
    }

    /// Parses `z/x/y` tile coordinates from any `:`-separated segment of `batchKey`.
    static func parseTilePropKey(_ batchKey: String) -> (z: Int, x: Int, y: Int)? {
        for part in batchKey.split(separator: ":") {
            let trimmed = part.trimmingCharacters(in: .whitespaces)
            let segs = trimmed.split(separator: "/")
            guard segs.count == 3,
                  let z = Int(segs[0]),
                  let x = Int(segs[1]),
                  let y = Int(segs[2]),
                  (0...22).contains(z) else {
                continue
            }
            let n = 1 << z
            if x >= 0 && x < n && y >= 0 && y < n {
                return (z, x, y)
            }
        }
        return nil
    }

    /// Center `(lat, lng)` in degrees of slippy-map tile `(z, x, y)`.
    static func tileCenterGeo(z: Int, x: Int, y: Int) -> (lat: Double, lng: Double) {
        let clampedZ = min(max(z, 0), 22)
        let n = Double(1 << clampedZ)
        let nx = (Double(x) + 0.5) / n
        let ny = (Double(y) + 0.5) / n
        let lng = ImmersiveMapProjection.longitude(fromNormalizedWorldX: nx) * 180.0 / .pi
        let lat = ImmersiveMapProjection.latitude(fromNormalizedWorldY: ny) * 180.0 / .pi
        return (lat, lng)
    }

    /// Upstream `TileQuarters` quadrant (`0=NW, 1=NE, 2=SW, 3=SE`) relative to tile `(z, x, y)` Mercator midpoint.
    static func tilePropQuarter(z: Int, x: Int, y: Int, longitude: Double, latitude: Double) -> Int {
        let clampedZ = min(max(z, 0), 22)
        let n = Double(1 << clampedZ)
        let midNx = (Double(x) + 0.5) / n
        let midNy = (Double(y) + 0.5) / n
        let norm = ImmersiveMapProjection.worldMercator(
            latitude: latitude * .pi / 180.0,
            longitude: longitude * .pi / 180.0
        )
        let qx = norm.x >= midNx ? 1 : 0
        let qy = norm.y >= midNy ? 1 : 0
        return qx | (qy << 1)
    }

    /// Upstream smooth zoom thinning: `share = min(1.0, pow(2.0, zoom - fullDensityZoom))`.
    static func tilePropDensityShare(maxDrawDistanceMeters: Double, zoom: Double) -> Float {
        if maxDrawDistanceMeters > 700.0 {
            return 1.0
        }
        let minZoom = maxDrawDistanceMeters <= 160.0 ? tilePropGroundScatterMinZoom : tilePropMinimumZoom
        guard zoom >= minZoom else { return 0.0 }
        return Float(min(1.0, pow(2.0, zoom - tilePropFullDensityZoom)))
    }

    /// Upstream `TreeDrawer.Item.instanceRanges` per-quarter prefix count:
    /// `min(quarterLen, max(ceil(quarterLen * share), 1))` when `share > 0 && quarterLen > 0`, else `0`.
    static func tilePropQuarterDrawnCount(quarterLen: Int, share: Float) -> Int {
        guard quarterLen > 0, share > 0.0 else { return 0 }
        if share >= 1.0 { return quarterLen }
        let raw = Int((Float(quarterLen) * share).rounded(.up))
        return min(max(raw, 1), quarterLen)
    }

    /// Upstream `TreeRenderSubsystem`: `detail 0` at `zoom >= 16.5`, `detail 1` below `16.5`.
    static func tilePropDetailLevel(zoom: Double) -> Int {
        zoom >= tilePropNearDetailZoom ? 0 : 1
    }

    /// Returns `true` when the closest XY point on the tile-local AABB `[aabbMin, aabbMax]`
    /// to `eyeLocal` lies within `maxDrawDistanceMeters` metres.
    static func tileAABBWithinXYDistance(
        eyeLocal: SIMD3<Float>,
        aabbMin: SIMD3<Float>,
        aabbMax: SIMD3<Float>,
        maxDrawDistanceMeters: Float
    ) -> Bool {
        let cx = min(max(eyeLocal.x, aabbMin.x), aabbMax.x)
        let cy = min(max(eyeLocal.y, aabbMin.y), aabbMax.y)
        return hypot(cx - eyeLocal.x, cy - eyeLocal.y) <= maxDrawDistanceMeters
    }

    /// Exact 8-corner clip-space AABB frustum test against a column-major `pvTile` matrix
    /// using `[0, 1]` clip Z (Metal / WebGPU / Vulkan).
    /// Returns `false` (culled) if all 8 corners fail any single frustum plane:
    /// `cx < -cw`, `cx > cw`, `cy < -cw`, `cy > cw`, `cz < 0`, `cz > cw`, or `cw <= 0`.
    static func isTileAABBVisibleInClip(
        pvTile: simd_float4x4,
        aabbMin: SIMD3<Float>,
        aabbMax: SIMD3<Float>,
        zPadMeters: Float = 0.0
    ) -> Bool {
        let c0 = pvTile.columns.0
        let c1 = pvTile.columns.1
        let c2 = pvTile.columns.2
        let c3 = pvTile.columns.3
        let xs = (aabbMin.x, aabbMax.x)
        let ys = (aabbMin.y, aabbMax.y)
        let zs = (aabbMin.z - zPadMeters, aabbMax.z + zPadMeters)

        var allLeft = true
        var allRight = true
        var allBottom = true
        var allTop = true
        var allNear = true
        var allFar = true
        var allBehind = true

        for ix in 0..<2 {
            let x = ix == 0 ? xs.0 : xs.1
            let vX = c0 * x + c3
            for iy in 0..<2 {
                let y = iy == 0 ? ys.0 : ys.1
                let vXY = vX + c1 * y
                for iz in 0..<2 {
                    let z = iz == 0 ? zs.0 : zs.1
                    let clip = vXY + c2 * z
                    let cw = clip.w
                    if clip.x >= -cw { allLeft = false }
                    if clip.x <= cw { allRight = false }
                    if clip.y >= -cw { allBottom = false }
                    if clip.y <= cw { allTop = false }
                    if clip.z >= 0.0 { allNear = false }
                    if clip.z <= cw { allFar = false }
                    if cw > 0.0 { allBehind = false }
                }
            }
        }
        return !(allLeft || allRight || allBottom || allTop || allNear || allFar || allBehind)
    }

    /// Partitions `instances` into 4 geographic quarters (`TileQuarters`), sorts each deterministically
    /// by `scatter.rs::hash` priority, and enforces `cap <= tilePropMaximumPerTile (4000)`.
    static func partitionAndSortTileQuarters(
        tile: (z: Int, x: Int, y: Int),
        instances: [EndureInstanceInput],
        cap: Int = tilePropMaximumPerTile
    ) -> (quarters: [[EndureInstanceInput]], quarterStarts: [Int]) {
        var buckets: [[(prio: UInt32, cx: UInt32, cy: UInt32, idx: Int, inst: EndureInstanceInput)]] =
            Array(repeating: [], count: 4)
        for (idx, inst) in instances.enumerated() {
            let q = tilePropQuarter(z: tile.z, x: tile.x, y: tile.y, longitude: inst.longitude, latitude: inst.latitude)
            let p = treeInstancePriority(longitude: inst.longitude, latitude: inst.latitude)
            buckets[q].append((p.0, p.1, p.2, idx, inst))
        }
        for q in 0..<4 {
            buckets[q].sort { a, b in
                if a.prio != b.prio { return a.prio < b.prio }
                if a.cx != b.cx { return a.cx < b.cx }
                if a.cy != b.cy { return a.cy < b.cy }
                return a.idx < b.idx
            }
        }
        let total = buckets.reduce(0) { $0 + $1.count }
        let maxTotal = min(max(cap, 0), tilePropMaximumPerTile)
        if total > maxTotal {
            var keep = [0, 0, 0, 0]
            var kept = 0
            for q in 0..<4 {
                keep[q] = (buckets[q].count * maxTotal) / total
                kept += keep[q]
            }
            var rem = max(0, maxTotal - kept)
            for q in 0..<4 where rem > 0 {
                if keep[q] < buckets[q].count {
                    keep[q] += 1
                    rem -= 1
                }
            }
            for q in 0..<4 {
                if buckets[q].count > keep[q] {
                    buckets[q].removeLast(buckets[q].count - keep[q])
                }
            }
        }
        var outQuarters: [[EndureInstanceInput]] = []
        outQuarters.reserveCapacity(4)
        var starts: [Int] = []
        starts.reserveCapacity(5)
        var cursor = 0
        for q in 0..<4 {
            starts.append(cursor)
            let qInsts = buckets[q].map(\.inst)
            cursor += qInsts.count
            outQuarters.append(qInsts)
        }
        starts.append(cursor)
        return (outQuarters, starts)
    }

    struct SharedKitPalette {
        let id: String
        let texture: MTLTexture
        let byteSize: Int
        let revision: UInt64
    }

    struct KitModuleMesh {
        let key: String
        let paletteId: String
        let buffer: MTLBuffer
        let vertexOffset: Int
        let stdIndexOffset: Int
        let stdIndexCount: Int
        let nightIndexOffset: Int
        let nightIndexCount: Int
        let byteSize: Int
        var lastUsedFrame: UInt64
        let revision: UInt64
    }

    /// Coarsest camera zoom at which pack-building kit tiles draw (`trees.rs` pattern;
    /// procedural buildings cover far zoom below this).
    static let kitMinimumZoom: Double = 14.5
    /// Camera zoom at which pack-building kit tiles reach 100% instance density.
    static let kitFullDensityZoom: Double = 16.5
    /// Maximum distance from the camera eye (in metres) for drawing pack-building kit tiles/instances.
    static let kitMaxDrawDistanceMetres: Float = 600.0
    /// Conservative half-extent padding (metres) added around instance origins when forming
    /// a kit tile's local AABB for 600 m distance culling.
    static let kitTileAABBPadMetres: Float = 40.0

    /// Linearly ramps drawn kit instance share from `0.25` at `kitMinimumZoom` (14.5)
    /// to `1.0` at `kitFullDensityZoom` (16.5), returning `0.0` below `kitMinimumZoom`.
    static func kitDensityShare(zoom: Double) -> Float {
        guard zoom >= kitMinimumZoom else { return 0.0 }
        let span = max(kitFullDensityZoom - kitMinimumZoom, 1e-6)
        let t = min(max((zoom - kitMinimumZoom) / span, 0.0), 1.0)
        return Float(0.25 + 0.75 * t)
    }

    /// Prefix-slices one non-empty `EndureKitTileRange`:
    /// `ceil(count * share).clamp(1, count)` when `share > 0`, or `0` below `kitMinimumZoom`.
    static func kitThinnedCount(instanceCount: Int, share: Float) -> Int {
        guard instanceCount > 0, share > 0.0 else { return 0 }
        let raw = Int(ceil(Float(instanceCount) * share))
        return min(max(raw, 1), instanceCount)
    }

    struct KitTileInstances {
        let tileKey: String
        let tile: Tile
        let tileLat: Double
        let tileLng: Double
        let instanceBuffer: MTLBuffer
        let instanceCount: Int
        let ranges: [EndureKitTileRange]
        let buildingPickSpans: [EndureBuildingPickSpan]
        /// Tile-local Z-up AABB in metres around all instance origins (padded for building extents).
        let aabbMinM: SIMD3<Float>
        let aabbMaxM: SIMD3<Float>
        let byteSize: Int
        let revision: UInt64
    }

    private struct PreparedKitTileDraw {
        let tile: KitTileInstances
        let uniform: EndureKitTileUniform
        let reliefUniforms: EndureKitReliefUniforms
        let reliefTexture: MTLTexture
        let thinnedRanges: [(rangeIndex: Int, drawnCount: Int)]
    }

    private struct RouteGPU {
        let originLat: Double
        let originLng: Double
        let vertexBuffer: MTLBuffer
        let indexBuffer: MTLBuffer
        let indexCount: Int
        let route: EndureDrapedRoute
        let gpuBytes: Int
    }

    private struct VolumeGPU {
        let originLat: Double
        let originLng: Double
        let vertexBuffer: MTLBuffer
        let indexBuffer: MTLBuffer
        let indexCount: Int
        let gpuBytes: Int
    }

    private let device: MTLDevice
    private let source: EndureRenderSource
    private let resources: EndureSharedResources
    private let depthDisabledState: MTLDepthStencilState
    private let reliefStore: GroundReliefStore?
    private let shadowMapTextureProvider: () -> MTLTexture?
    private let shadowFallbackTexture: MTLTexture

    // Cached GPU resources (retained across frames until updated or removed).
    private var paletteTexture: MTLTexture?
    private var facadeAtlasTexture: MTLTexture?
    private var texturesRevision: UInt64 = 0
    private var texturesGpuBytes: Int = 0

    /// Most recent procedural building buffer validation error rejected by `syncBuildingTiles`.
    private(set) var lastBuildingBufferError: EndureBuildingBufferError?

    /// Returns true when an instanced prop at `(latitude, longitude)` lies inside any
    /// active archive model's flat-world 2D footprint/AABB and must be suppressed.
    static func shouldSuppressInstancedProp(latitude: Double,
                                            longitude: Double,
                                            flatRenderPan: SIMD2<Double>,
                                            renderMapSize: Double,
                                            archiveFootprints: ArchiveModelFootprintIndex) -> Bool {
        guard archiveFootprints.isEmpty == false else { return false }
        let xy = ImmersiveMapProjection.flatWorldPosition(
            latitude: latitude * .pi / 180.0,
            longitude: longitude * .pi / 180.0,
            flatRenderPan: flatRenderPan,
            renderMapSize: renderMapSize
        )
        return archiveFootprints.contains(flatWorldXY: xy)
    }

    private var buildingTilesGPU: [String: BuildingTileGPU] = [:]
    private var waterTilesGPU: [String: WaterTileGPU] = [:]
    private var sharedInstancedTextures: [SharedInstancedTextureKey: SharedInstancedTexture] = [:]
    private var nextSharedInstancedTextureId: UInt32 = 1
    private var nextInstancedAssetMeshId: UInt32 = 1
    private var nextTilePropCameraId: UInt32 = 1
    private var tilePropCameraIdByKey: [TilePropCameraKey: UInt32] = [:]
    private var instancedAssetsGPU: [String: InstancedAssetGPU] = [:]
    private var instancedAssetRegistryVersion: UInt64 = 1
    private var instancedBatchPools: [String: InstancedBatchBufferPool] = [:]
    private var buildingTileParsedKeys: [String: TilePropTileKey?] = [:]
    private var buildingsSignatureByTileScratch: [TilePropTileKey: Int] = [:]
    private var tilePropTotalsScratch: [TilePropTileKey: Int] = [:]
    private static let tilePropCameraStride: Int = 256
    private static let tilePropCameraSubSlots: Int = 3 // 0: world, 1: nearShadow, 2: farShadow
    private var tilePropCameraBuffer: MTLBuffer?
    private var tilePropCameraBufferCapacityPerRing: Int = 0
    private var currentTilePropCameraRingSlot: Int = 0
    private var instancedRecordsScratch: [EndureInstanceRecord] = []
    private(set) var instancedBufferAllocationsTotal: UInt64 = 0
    private(set) var instancedBatchRebuildsTotal: UInt64 = 0
    var sharedInstancedTextureCount: Int { sharedInstancedTextures.count }
    var preparedInstancedDrawCount: Int { preparedInstancedDraws.count }
    var preparedInstancedInstanceCount: Int { preparedInstancedDraws.reduce(0) { $0 + $1.instanceCount } }
    var drawnInstancedPropCount: Int { preparedInstancedInstanceCount }
    var drawnInstancedTriangleCount: Int {
        preparedInstancedDraws.reduce(0) { $0 + ($1.asset.indexCount / 3) * $1.instanceCount }
    }

    // Tree-pattern pack-building kit GPU caches (separate 48 MiB module LRU budget).
    static let defaultKitMeshBudgetBytes: Int = 48 * 1024 * 1024
    var kitMeshBudgetBytes: Int = EndureWorldRenderSubsystem.defaultKitMeshBudgetBytes
    private(set) var kitPalettes: [String: SharedKitPalette] = [:]
    private(set) var kitModules: [String: KitModuleMesh] = [:]
    private(set) var kitTiles: [String: KitTileInstances] = [:]
    private(set) var kitModuleRefcounts: [String: Int] = [:]
    private(set) var kitModulesDrawnThisFrame: Set<String> = []
    private(set) var kitModuleEvictionsTotal: UInt64 = 0
    private var lastSnapshotCpuPackBytes: UInt64 = 0
    private var loadedImmKitPacks: [String: LoadedImmKitPack] = [:]
    private var frameCounter: UInt64 = 0

    private var routeMeshesGPU: [RouteGPU] = []
    private var routeMeshesRevision: UInt64 = 0
    private var mvtRouteMeshesGPU: [RouteGPU] = []
    private var mvtRouteSignature: (overlayRev: UInt64, storeRev: UInt64, zoomBucket: Int, tilesHash: Int) = (0, 0, -1, 0)
    private var volumeMeshGPU: VolumeGPU?
    private var volumeMeshRevision: UInt64 = 0
    private var cachedReliefSignature: GroundReliefFrame.ShadowSignature?
    private let buildingReliefLifts = EndureBuildingReliefLifts()
    private let propGroundCache = EndurePropGroundCache()

    // Per-frame prepared draw lists.
    private var currentSnapshot: EndureWorldSnapshot?
    private var currentEnvUniforms = EndureEnvironmentUniforms()
    private var currentMetersPerUnit: Float = 1.0
    private var lastPreparedPickState: EndurePickFrameState?
    private var lastSeenArchiveFootprints: ArchiveModelFootprintIndex = .empty
    private var lastSeenDrawnArchiveTiles: [DrawnArchiveModelTile] = []
    private var preparedBuildingDraws: [PreparedBuildingDraw] = []
    private var preparedTilePropCameras: [TilePropCameraCache] = []
    private var preparedTilePropCameraIndexByKey: [TilePropCameraKey: Int] = [:]
    private var preparedInstancedDraws: [PreparedInstancedBatch] = []
    private var preparedInstancedShadowDraws: [PreparedInstancedBatch] = []
    private var preparedKitTileDraws: [PreparedKitTileDraw] = []
    private(set) var preparedKitActiveTileKeys: Set<String> = []
    private(set) var preparedKitLiftsByTile: [String: [Float]] = [:]
    private(set) var kitDrawnInstancesLastFrame: Int = 0
    private var preparedWaterDraws: [PreparedWaterDraw] = []
    private var preparedRouteDraws: [(route: RouteGPU, camera: EndureOverlayCamera)] = []
    private var preparedMvtRouteDraws: [(route: RouteGPU, camera: EndureOverlayCamera)] = []
    private var preparedVolumeDraw: (volume: VolumeGPU, camera: EndureOverlayCamera)?
    private var preparedUserLocationDraws: [EndureUserLocationUniforms] = []
    private var preparedWeatherCamera: EndureWeatherCamera?
    private var preparedLightningBuffer: MTLBuffer?
    private var preparedLightningVertexCount: Int = 0
    private var needsSceneModelsLayer: Bool = false
    private var needsAppLayersLayer: Bool = false

    init(device: MTLDevice,
         source: EndureRenderSource,
         resources: EndureSharedResources,
         depthDisabledState: MTLDepthStencilState,
         reliefStore: GroundReliefStore? = nil,
         shadowMapTextureProvider: @escaping () -> MTLTexture?,
         shadowFallbackTexture: MTLTexture) {
        self.device = device
        self.source = source
        self.resources = resources
        self.depthDisabledState = depthDisabledState
        self.reliefStore = reliefStore
        self.shadowMapTextureProvider = shadowMapTextureProvider
        self.shadowFallbackTexture = shadowFallbackTexture
    }

    func update(frameContext: FrameContext) {
        frameCounter &+= 1
        preparedBuildingDraws.removeAll(keepingCapacity: true)
        preparedTilePropCameras.removeAll(keepingCapacity: true)
        preparedTilePropCameraIndexByKey.removeAll(keepingCapacity: true)
        preparedInstancedDraws.removeAll(keepingCapacity: true)
        preparedInstancedShadowDraws.removeAll(keepingCapacity: true)
        preparedKitTileDraws.removeAll(keepingCapacity: true)
        preparedKitActiveTileKeys.removeAll(keepingCapacity: true)
        preparedKitLiftsByTile.removeAll(keepingCapacity: true)
        kitDrawnInstancesLastFrame = 0
        preparedWaterDraws.removeAll(keepingCapacity: true)
        preparedRouteDraws.removeAll(keepingCapacity: true)
        preparedMvtRouteDraws.removeAll(keepingCapacity: true)
        preparedVolumeDraw = nil
        preparedUserLocationDraws.removeAll(keepingCapacity: true)
        preparedWeatherCamera = nil
        preparedLightningBuffer = nil
        preparedLightningVertexCount = 0
        lastPreparedPickState = nil
        lastSeenArchiveFootprints = .empty
        lastSeenDrawnArchiveTiles = []
        needsSceneModelsLayer = false
        needsAppLayersLayer = false

        // Report ModelArchive replaced OSM IDs back to the controller when already populated
        // (also refreshed in `prepareGPU(frameContext:)` after `ModelTileRenderSubsystem.update`).
        let modelArchiveReplaced = frameContext.state[SceneModelFrameState.self].replacedBuildings.allModelArchiveIds
        if modelArchiveReplaced.isEmpty == false {
            source.reportModelArchiveReplacedOsmIds(modelArchiveReplaced)
        }

        guard let snapshot = source.currentEndureSnapshot() else {
            currentSnapshot = nil
            releaseAllGPUResources()
            return
        }
        currentSnapshot = snapshot

        // Record camera pick state on every frame (even if no Endure geometry is loaded yet,
        // so ground/scene-model picking still works).
        let flatState = frameContext.resolvedPresentation.flatRenderState
        let cameraUniform = frameContext.cameraUniform
        let relief = frameContext.services.groundRelief
        let groundPlacements = frameContext.state[TilePlacementState.self].placeTilesContext.tilePlacements
        let reliefActive = relief?.isActive == true
        let reliefDatum = reliefActive ? (relief?.datumMetres ?? 0) : 0
        let reliefStrength = reliefActive ? (relief?.strength ?? 0) : 0
        let reliefUnits = reliefActive ? (relief?.worldUnitsPerMetre ?? 0) : 0

        // Feed hidden building IDs & procedurally covered tiles (including active kit tiles)
        // into SceneModelFrameState BEFORE BuildingExtrusionRenderSubsystem runs (D-24: zero double buildings!).
        let hasActiveKitTiles = snapshot.kitTiles.values.contains {
            $0.instances.isEmpty == false && $0.ranges.isEmpty == false
        }
        if snapshot.hiddenBuildingOsmIds.isEmpty == false
            || snapshot.buildingTiles.isEmpty == false
            || hasActiveKitTiles {
            var smState = frameContext.state[SceneModelFrameState.self]
            if snapshot.hiddenBuildingOsmIds.isEmpty == false {
                smState.replacedBuildings.appHiddenOsmIds.formUnion(snapshot.hiddenBuildingOsmIds)
            }
            for tilePayload in snapshot.buildingTiles.values {
                smState.replacedBuildings.proceduralCoveredTiles.insert(tilePayload.tile)
            }
            for kitPayload in snapshot.kitTiles.values where kitPayload.instances.isEmpty == false && kitPayload.ranges.isEmpty == false {
                let kitTileCoord = EndureReliefResolver.tileForEndureKey(
                    kitPayload.tileKey,
                    swLat: kitPayload.tileLat,
                    swLng: kitPayload.tileLng
                )
                smState.replacedBuildings.proceduralCoveredTiles.insert(kitTileCoord)
            }
            frameContext.state[SceneModelFrameState.self] = smState
        }

        // Synchronize GPU buffers/textures with the snapshot.
        syncTextures(snapshot.textures)
        syncBuildingTiles(snapshot.buildingTiles)
        syncWaterTiles(snapshot.waterTiles)
        syncInstancedAssets(snapshot.instancedAssets)
        syncKitResources(snapshot: snapshot)

        // Rebuild draped routes & overlay volumes when input revision or terrain changes.
        let currentReliefSig = relief?.liftShadowSignature
        let reliefChanged = currentReliefSig != cachedReliefSignature
        if reliefChanged {
            cachedReliefSignature = currentReliefSig
        }
        let elevSampler: (Double, Double) -> Double? = { [reliefStore] lng, lat in
            if let relief, relief.isActive,
               let sampled = EndureReliefResolver.sampleGroundMeters(latitude: lat,
                                                                     longitude: lng,
                                                                     placements: groundPlacements,
                                                                     relief: relief) {
                return Double(sampled.metres)
            }
            return reliefStore?.elevationMetres(longitude: lng, latitude: lat)
        }
        if snapshot.drapedRoutesRevision != routeMeshesRevision || (reliefChanged && snapshot.drapedRoutes.isEmpty == false) {
            rebuildRoutes(snapshot.drapedRoutes, revision: snapshot.drapedRoutesRevision, elevationSampler: elevSampler)
        }
        if snapshot.overlayVolumesRevision != volumeMeshRevision || (reliefChanged && snapshot.overlayVolumes.isEmpty == false) {
            rebuildVolumes(snapshot.overlayVolumes, revision: snapshot.overlayVolumesRevision, elevationSampler: elevSampler)
        }

        let drawnArchiveModelTiles = frameContext.renderSurfaceMode == .flat
            ? frameContext.state[SceneModelFrameState.self].drawnArchiveModelTiles
            : []
        let archiveModelFootprints = frameContext.renderSurfaceMode == .flat
            ? frameContext.state[SceneModelFrameState.self].archiveModelFootprints
            : .empty
        lastSeenDrawnArchiveTiles = drawnArchiveModelTiles
        lastSeenArchiveFootprints = archiveModelFootprints

        // Endure 3D world geometry renders in flat presentation mode.
        guard frameContext.renderSurfaceMode == .flat, snapshot.hasRenderableContent else {
            let pickState = EndurePickFrameState(
                projectionView: cameraUniform.matrix,
                inverseProjectionView: cameraUniform.matrix.inverse,
                cameraEyeWorld: cameraUniform.eye,
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize,
                isFlatMode: frameContext.renderSurfaceMode == .flat,
                planningZoom: frameContext.planningZoom,
                reliefDatumMetres: reliefDatum,
                reliefStrength: reliefStrength,
                reliefUnitsPerMetre: reliefUnits,
                activeKitTileKeys: [],
                drawnArchiveModelTiles: drawnArchiveModelTiles,
                archiveModelFootprints: archiveModelFootprints
            )
            lastPreparedPickState = pickState
            source.recordPickFrameState(pickState)
            kitModulesDrawnThisFrame.removeAll(keepingCapacity: true)
            source.reportGpuStats(computeGpuStats())
            return
        }

        let centerMerc = frameContext.mapCameraState.centerWorldMercator
        let cameraLat = ImmersiveMapProjection.latitude(fromNormalizedWorldY: centerMerc.y) * 180.0 / .pi
        let cameraLng = ImmersiveMapProjection.longitude(fromNormalizedWorldX: centerMerc.x) * 180.0 / .pi
        let centerUpm = Float(ImmersiveMapProjection.worldUnitsPerMeter(
            latitudeRadians: cameraLat * .pi / 180.0,
            renderMapSize: flatState.renderMapSize
        ))
        currentMetersPerUnit = 1.0 / max(centerUpm, 1e-9)

        currentEnvUniforms = snapshot.environment.makeUniforms(
            frameTimeSeconds: Float(frameContext.time),
            highlightSeedOverride: (snapshot.highlightedBuildingSeed >= 0 || snapshot.highlightedBuildingSeed < -1.5)
                ? snapshot.highlightedBuildingSeed
                : nil,
            weatherOverride: snapshot.weather,
            metersPerWorldUnit: currentMetersPerUnit
        )

        // 1. Prepare procedural building tiles + per-building GPU displacement relief lifts.
        let sortedBuildingTiles = buildingTilesGPU.values.sorted { $0.key < $1.key }
        let liftInputs = sortedBuildingTiles.map {
            (key: $0.key, tile: $0.tile, revision: $0.revision, buildingAnchors: $0.buildingAnchors)
        }
        let resolvedBuildingLifts = buildingReliefLifts.update(
            tiles: liftInputs,
            placements: groundPlacements,
            relief: relief,
            device: device
        )
        var buildingUpperLiftsByTile: [String: [Float]] = [:]
        buildingUpperLiftsByTile.reserveCapacity(sortedBuildingTiles.count)

        for tileGPU in sortedBuildingTiles {
            let tileUniform = EndurePickMath.makeKitTileUniform(
                originLat: tileGPU.tileLat,
                originLng: tileGPU.tileLng,
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize
            )
            let resolvedLift = resolvedBuildingLifts[tileGPU.key]
            let liftUniforms = resolvedLift?.uniforms ?? .disabled
            let liftBuffer = resolvedLift?.buffer ?? resources.fallbackBuildingLiftBuffer
            let reliefTex = resolvedLift?.ground?.texture ?? resources.fallbackReliefTexture
            if let uppers = resolvedLift?.upperLifts, uppers.isEmpty == false {
                buildingUpperLiftsByTile[tileGPU.key] = uppers
            }
            preparedBuildingDraws.append(PreparedBuildingDraw(
                tile: tileGPU,
                tileUniform: tileUniform,
                reliefUniforms: liftUniforms,
                liftBuffer: liftBuffer,
                reliefTexture: reliefTex
            ))
            if tileGPU.contactIndexBuffer != nil && tileGPU.contactIndexCount > 0 {
                needsSceneModelsLayer = true
            }
        }

        // 2. Prepare instanced batches:
        //    - Zoom prefix-thinning by maxDrawDistanceMeters tier (priority-ordered blue-noise prefix slice)
        //    - Fast per-tile bounding-sphere distance & frustum early-out (skips distant/off-screen tiles in O(1))
        //    - Triple-buffered growable MTLBuffer pool per batch (ZERO per-frame MTLBuffer allocations once warm)
        //    - 1 GPU instanced draw call per model per tile
        let propGroundMetersByBatch = prepareInstancedBatches(
            snapshot: snapshot,
            frameContext: frameContext,
            cameraLat: cameraLat,
            cameraLng: cameraLng,
            groundPlacements: groundPlacements,
            relief: relief,
            reliefActive: reliefActive,
            reliefDatum: reliefDatum,
            reliefStrength: reliefStrength,
            reliefUnits: reliefUnits,
            archiveModelFootprints: archiveModelFootprints
        )

        // 2b. Prepare tree-pattern kit tiles (ZERO per-frame MTLBuffer allocations; only 80B + 32B uniforms per tile).
        // Mirrors `ImmersiveMapCore` / `trees.rs`: no draws below `kitMinimumZoom` (14.5),
        // linear density ramp 0.25..1.0 over 14.5..16.5, and 600 m tile AABB cull against camera eye.
        prepareKitTileDraws(
            planningZoom: frameContext.planningZoom,
            cameraEye: cameraUniform.eye,
            flatRenderPan: flatState.pan,
            renderMapSize: flatState.renderMapSize,
            placements: groundPlacements,
            relief: relief
        )

        let pickState = EndurePickFrameState(
            projectionView: cameraUniform.matrix,
            inverseProjectionView: cameraUniform.matrix.inverse,
            cameraEyeWorld: cameraUniform.eye,
            flatRenderPan: flatState.pan,
            renderMapSize: flatState.renderMapSize,
            isFlatMode: true,
            planningZoom: frameContext.planningZoom,
            reliefDatumMetres: reliefDatum,
            reliefStrength: reliefStrength,
            reliefUnitsPerMetre: reliefUnits,
            buildingUpperLiftsByTile: buildingUpperLiftsByTile,
            kitLiftsByTile: preparedKitLiftsByTile,
            activeKitTileKeys: preparedKitActiveTileKeys,
            propGroundMetersByBatch: propGroundMetersByBatch,
            drawnArchiveModelTiles: drawnArchiveModelTiles,
            archiveModelFootprints: archiveModelFootprints
        )
        lastPreparedPickState = pickState
        source.recordPickFrameState(pickState)

        // Report separate GPU memory breakdown (buildings/water vs kits + drawn instance count) for telemetry & eviction.
        source.reportGpuStats(computeGpuStats())

        // Notify shadow pass gate & shadow reuse signature when Endure buildings, kit tiles, or instanced props cast shadows.
        let hasInstancedShadowCasters = preparedInstancedShadowDraws.isEmpty == false || preparedInstancedDraws.isEmpty == false
        if preparedBuildingDraws.isEmpty == false || hasInstancedShadowCasters || preparedKitTileDraws.isEmpty == false {
            var smState = frameContext.state[SceneModelFrameState.self]
            smState.hasShadowCasters = true
            smState.hasMovingShadowCasters = smState.hasMovingShadowCasters || hasInstancedShadowCasters
            var casterHasher = Hasher()
            for b in preparedBuildingDraws {
                casterHasher.combine(b.tile.key)
                casterHasher.combine(b.tile.revision)
                casterHasher.combine(b.reliefUniforms.frame.w)
                casterHasher.combine(b.reliefUniforms.subrect.x)
                casterHasher.combine(b.reliefUniforms.subrect.y)
                casterHasher.combine(b.reliefUniforms.subrect.z)
            }
            for k in preparedKitTileDraws {
                casterHasher.combine(k.tile.tileKey)
                casterHasher.combine(k.tile.revision)
                for r in k.thinnedRanges {
                    casterHasher.combine(r.rangeIndex)
                    casterHasher.combine(r.drawnCount)
                }
            }
            smState.endureShadowSignature = EndureShadowSignature(
                reliefVersion: reliefActive ? (relief?.version ?? 0) : 0,
                datumMetres: reliefDatum,
                strength: reliefStrength,
                worldUnitsPerMetre: reliefUnits,
                castersHash: casterHasher.finalize()
            )
            frameContext.state[SceneModelFrameState.self] = smState
        }

        // 3. Prepare water tiles (uniform tile_u, originZ = 0, GPU displacement lift + clearance).
        for waterGPU in waterTilesGPU.values {
            let waterGround: GroundRelief?
            if let relief, relief.isActive,
               let disp = EndureReliefResolver.displacement(for: waterGPU.tile, placements: groundPlacements, relief: relief) {
                waterGround = relief.relief(for: waterGPU.tile, terrain: disp)
            } else {
                waterGround = nil
            }
            let waterTileU = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: waterGPU.originLat * .pi / 180.0,
                renderMapSize: flatState.renderMapSize
            ))
            let waterReliefUniforms = EndureReliefResolver.surfaceReliefUniforms(
                for: waterGPU.tile,
                ground: waterGround,
                frame: relief,
                aux: waterTileU
            )
            let tileUniform = EndurePickMath.makeWaterTileUniform(
                originLat: waterGPU.originLat,
                originLng: waterGPU.originLng,
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize
            )
            preparedWaterDraws.append(PreparedWaterDraw(
                water: waterGPU,
                tileUniform: tileUniform,
                reliefUniforms: waterReliefUniforms,
                reliefTexture: waterGround?.texture ?? resources.fallbackReliefTexture
            ))
            needsAppLayersLayer = true
        }

        // 4. Prepare draped routes (CPU Z-up vertices hold absolute terrain elevation in pz).
        for routeGPU in routeMeshesGPU {
            let glowBoost = max(routeGPU.route.glowWidthFraction * 2.5, 0.8)
            let overlayParams = SIMD4<Float>(
                routeGPU.route.progress,
                routeGPU.route.widthMeters,
                glowBoost,
                routeGPU.route.activeColor.w
            )
            let camera = EndurePickMath.makeOverlayCamera(
                originLat: routeGPU.originLat,
                originLng: routeGPU.originLng,
                cameraUniform: cameraUniform,
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize,
                reliefDatumMetres: reliefDatum,
                reliefStrength: reliefStrength,
                reliefUnitsPerMetre: reliefUnits,
                applyReliefToLocalZ: true,
                overlayParams: overlayParams
            )
            preparedRouteDraws.append((routeGPU, camera))
            needsAppLayersLayer = true
        }

        // 5. Prepare overlay volumes (CPU Z-up vertices hold absolute terrain elevation in pz).
        if let volumeMeshGPU {
            let camera = EndurePickMath.makeOverlayCamera(
                originLat: volumeMeshGPU.originLat,
                originLng: volumeMeshGPU.originLng,
                cameraUniform: cameraUniform,
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize,
                reliefDatumMetres: reliefDatum,
                reliefStrength: reliefStrength,
                reliefUnitsPerMetre: reliefUnits,
                applyReliefToLocalZ: true,
                overlayParams: .zero
            )
            preparedVolumeDraw = (volumeMeshGPU, camera)
            needsAppLayersLayer = true
        }

        // 6. Prepare Secondary MVT Route Overlays (async tile fetches + Metal route ribbons in .appLayers).
        let visibleMvtOverlays = snapshot.mvtRouteOverlays.filter(\.visible)
        if visibleMvtOverlays.isEmpty == false {
            var allVisibleTilesByOverlay: [(EndureMvtRouteOverlayConfig, [EndureTileCoord])] = []
            var hasher = Hasher()
            let sourceRef = self.source
            for overlay in visibleMvtOverlays {
                let tiles = EndureVisibleTileMath.visibleTiles(
                    frameContext: frameContext,
                    minZoom: overlay.minZoom,
                    maxZoom: overlay.maxZoom
                )
                snapshot.mvtRouteTileStore.setVisibleTiles(tiles, forOverlayId: overlay.id)
                hasher.combine(overlay.id)
                for coord in tiles {
                    hasher.combine(coord)
                    snapshot.mvtRouteTileStore.scheduleFetchIfNeeded(overlay: overlay, coord: coord) {
                        sourceRef.requestOverlayFrame()
                    }
                }
                allVisibleTilesByOverlay.append((overlay, tiles))
            }
            let zoomBucket = Int(round(frameContext.planningZoom * 2.0))
            let newSig = (
                overlayRev: snapshot.mvtRouteOverlaysRevision,
                storeRev: snapshot.mvtRouteTileStore.revision,
                zoomBucket: zoomBucket,
                tilesHash: hasher.finalize()
            )
            if newSig != mvtRouteSignature {
                mvtRouteSignature = newSig
                var combinedRoutes: [EndureDrapedRoute] = []
                for (overlay, tiles) in allVisibleTilesByOverlay {
                    combinedRoutes.append(contentsOf: snapshot.mvtRouteTileStore.buildDrapedRoutes(
                        for: overlay,
                        visibleTiles: tiles,
                        zoom: frameContext.planningZoom
                    ))
                }
                rebuildMvtRoutes(combinedRoutes, elevationSampler: elevSampler)
            }
            for routeGPU in mvtRouteMeshesGPU {
                let glowBoost = max(routeGPU.route.glowWidthFraction * 2.5, 0.8)
                let overlayParams = SIMD4<Float>(
                    routeGPU.route.progress,
                    routeGPU.route.widthMeters,
                    glowBoost,
                    routeGPU.route.activeColor.w
                )
                let camera = EndurePickMath.makeOverlayCamera(
                    originLat: routeGPU.originLat,
                    originLng: routeGPU.originLng,
                    cameraUniform: cameraUniform,
                    flatRenderPan: flatState.pan,
                    renderMapSize: flatState.renderMapSize,
                    reliefDatumMetres: reliefDatum,
                    reliefStrength: reliefStrength,
                    reliefUnitsPerMetre: reliefUnits,
                    applyReliefToLocalZ: true,
                    overlayParams: overlayParams
                )
                preparedMvtRouteDraws.append((routeGPU, camera))
                needsAppLayersLayer = true
            }
        } else if mvtRouteMeshesGPU.isEmpty == false {
            mvtRouteMeshesGPU.removeAll()
            mvtRouteSignature = (0, 0, -1, 0)
        }

        // 7. Prepare Apple-Maps-style User Location Puck, Accuracy Circle & Heading Cone (.appLayers).
        if let userLoc = snapshot.userLocation, userLoc.isRenderable, let coord = userLoc.coordinate {
            let latRad = coord.latitude * .pi / 180.0
            let lngRad = coord.longitude * .pi / 180.0
            let centerXY = ImmersiveMapProjection.flatWorldPosition(
                latitude: latRad,
                longitude: lngRad,
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize
            )
            let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: latRad,
                renderMapSize: flatState.renderMapSize
            ))
            let elevMeters = elevSampler(coord.longitude, coord.latitude) ?? 0
            let worldZ: Float
            if reliefStrength > 0.001 && reliefUnits > 0 {
                worldZ = (Float(elevMeters) - reliefDatum) * reliefUnits * reliefStrength
            } else {
                worldZ = 0
            }
            // Keep puck radius ~10.5pt in screen space across zooms.
            let worldSizePerPoint = Float(flatState.renderMapSize) / Float(max(512.0 * pow(2.0, frameContext.planningZoom), 1.0))
            let puckRadiusWorld = max(10.5 * worldSizePerPoint, 1e-6)
            let accuracyRadiusWorld = Float(max(0, userLoc.accuracyMeters)) * upm
            let headingRad = Float((userLoc.headingDegrees ?? 0) * .pi / 180.0)
            let hasHeading: Float = userLoc.headingDegrees != nil ? 1.0 : 0.0
            let appleBlue = SIMD3<Float>(0.0, 122.0 / 255.0, 1.0)

            if accuracyRadiusWorld > puckRadiusWorld * 0.5 {
                preparedUserLocationDraws.append(EndureUserLocationUniforms(
                    mvp: cameraUniform.matrix,
                    centerAndHalfExtent: SIMD4<Float>(centerXY.x, centerXY.y, accuracyRadiusWorld * 1.05, worldZ),
                    radiiAndHeading: SIMD4<Float>(puckRadiusWorld, accuracyRadiusWorld, headingRad, hasHeading),
                    colorAndMode: SIMD4<Float>(appleBlue.x, appleBlue.y, appleBlue.z, 0.0)
                ))
            }
            preparedUserLocationDraws.append(EndureUserLocationUniforms(
                mvp: cameraUniform.matrix,
                centerAndHalfExtent: SIMD4<Float>(centerXY.x, centerXY.y, puckRadiusWorld * 3.8, worldZ),
                radiiAndHeading: SIMD4<Float>(puckRadiusWorld, accuracyRadiusWorld, headingRad, hasHeading),
                colorAndMode: SIMD4<Float>(appleBlue.x, appleBlue.y, appleBlue.z, 1.0)
            ))
            needsAppLayersLayer = true
        }

        // 8. Prepare GPU weather in flat Z-up world (precipitation + cloud strata dome + lightning bolts).
        let weather = snapshot.weather
        if weather.needsContinuousRendering {
            let eyeGeo = EndurePickMath.geoCoordinate(
                fromFlatWorldXY: SIMD2<Float>(cameraUniform.eye.x, cameraUniform.eye.y),
                flatRenderPan: flatState.pan,
                renderMapSize: flatState.renderMapSize
            )
            let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: eyeGeo.latitude * .pi / 180.0,
                renderMapSize: flatState.renderMapSize
            ))
            let metersPerUnit = 1.0 / max(upm, 1e-9)
            // Extract camera right & up vectors in flat Z-up world space (+X east, +Y north, +Z up).
            let view = frameContext.cameraMatrices.view
            let camRightWorld = simd_normalize(SIMD3<Float>(view.columns.0.x, view.columns.1.x, view.columns.2.x))
            let camUpWorld = simd_normalize(SIMD3<Float>(view.columns.0.y, view.columns.1.y, view.columns.2.y))

            let wgslSpecies: Float
            switch weather.precipMode {
            case .rain, .none:   wgslSpecies = 0.0
            case .snow:          wgslSpecies = 1.0
            case .sleet, .hail:  wgslSpecies = 2.0
            case .dust, .smoke:  wgslSpecies = 3.0
            }
            let domeRadiusM = max(weather.cloudAltitudeMeters * 2.0, 1800.0)
            preparedWeatherCamera = EndureWeatherCamera(
                projectionView: cameraUniform.matrix,
                cameraPos: SIMD4<Float>(cameraUniform.eye.x, cameraUniform.eye.y, cameraUniform.eye.z, metersPerUnit),
                cameraRight: SIMD4<Float>(camRightWorld.x, camRightWorld.y, camRightWorld.z, upm),
                cameraUp: SIMD4<Float>(camUpWorld.x, camUpWorld.y, camUpWorld.z, 0),
                weatherParams: SIMD4<Float>(wgslSpecies, weather.precipIntensity, domeRadiusM, weather.lightningFlash)
            )

            if weather.lightningSegments.isEmpty == false {
                var verts: [EndureLightningVertex] = []
                verts.reserveCapacity(weather.lightningSegments.count * 2)
                for seg in weather.lightningSegments {
                    // Convert camera-relative Y-up metres (east, up, north) -> flat Z-up world.
                    let sx = cameraUniform.eye.x + seg.startMeters.x * upm
                    let sy = cameraUniform.eye.y + seg.startMeters.z * upm
                    let sz = seg.startMeters.y * upm
                    let ex = cameraUniform.eye.x + seg.endMeters.x * upm
                    let ey = cameraUniform.eye.y + seg.endMeters.z * upm
                    let ez = seg.endMeters.y * upm
                    verts.append(EndureLightningVertex(px: sx, py: sy, pz: sz, intensity: seg.intensity))
                    verts.append(EndureLightningVertex(px: ex, py: ey, pz: ez, intensity: seg.intensity))
                }
                preparedLightningBuffer = device.makeBuffer(
                    bytes: verts,
                    length: verts.count * MemoryLayout<EndureLightningVertex>.stride,
                    options: .storageModeShared
                )
                preparedLightningVertexCount = verts.count
            }
            needsAppLayersLayer = true
        }
    }

    /// Runs after all subsystems' `update(frameContext:)` (including `ModelTileRenderSubsystem`),
    /// so `EndureWorld` can update BEFORE `BuildingExtrusion` (D-24) while still receiving
    /// same-frame `ModelArchive` replaced OSM IDs, drawn archive tiles, and archive footprints.
    func prepareGPU(frameContext: FrameContext) {
        let smState = frameContext.state[SceneModelFrameState.self]
        let modelArchiveReplaced = smState.replacedBuildings.allModelArchiveIds
        source.reportModelArchiveReplacedOsmIds(modelArchiveReplaced)

        guard frameContext.renderSurfaceMode == .flat else { return }
        let drawnArchiveModelTiles = smState.drawnArchiveModelTiles
        let archiveModelFootprints = smState.archiveModelFootprints

        let footprintsChanged = archiveModelFootprints != lastSeenArchiveFootprints
        let drawnTilesChanged = drawnArchiveModelTiles != lastSeenDrawnArchiveTiles
        guard footprintsChanged || drawnTilesChanged else { return }

        lastSeenArchiveFootprints = archiveModelFootprints
        lastSeenDrawnArchiveTiles = drawnArchiveModelTiles

        var updatedPropGrounds: [String: [Float]]?
        if footprintsChanged, let snapshot = currentSnapshot, snapshot.instancedBatches.isEmpty == false {
            let centerMerc = frameContext.mapCameraState.centerWorldMercator
            let cameraLat = ImmersiveMapProjection.latitude(fromNormalizedWorldY: centerMerc.y) * 180.0 / .pi
            let cameraLng = ImmersiveMapProjection.longitude(fromNormalizedWorldX: centerMerc.x) * 180.0 / .pi
            let relief = frameContext.services.groundRelief
            let groundPlacements = frameContext.state[TilePlacementState.self].placeTilesContext.tilePlacements
            let reliefActive = relief?.isActive == true
            let reliefDatum = reliefActive ? (relief?.datumMetres ?? 0) : 0
            let reliefStrength = reliefActive ? (relief?.strength ?? 0) : 0
            let reliefUnits = reliefActive ? (relief?.worldUnitsPerMetre ?? 0) : 0

            preparedTilePropCameras.removeAll(keepingCapacity: true)
            preparedTilePropCameraIndexByKey.removeAll(keepingCapacity: true)
            preparedInstancedDraws.removeAll(keepingCapacity: true)
            preparedInstancedShadowDraws.removeAll(keepingCapacity: true)
            updatedPropGrounds = prepareInstancedBatches(
                snapshot: snapshot,
                frameContext: frameContext,
                cameraLat: cameraLat,
                cameraLng: cameraLng,
                groundPlacements: groundPlacements,
                relief: relief,
                reliefActive: reliefActive,
                reliefDatum: reliefDatum,
                reliefStrength: reliefStrength,
                reliefUnits: reliefUnits,
                archiveModelFootprints: archiveModelFootprints
            )
        }

        if let prev = lastPreparedPickState {
            let updatedPick = EndurePickFrameState(
                projectionView: prev.projectionView,
                inverseProjectionView: prev.inverseProjectionView,
                cameraEyeWorld: prev.cameraEyeWorld,
                flatRenderPan: prev.flatRenderPan,
                renderMapSize: prev.renderMapSize,
                isFlatMode: prev.isFlatMode,
                planningZoom: prev.planningZoom,
                reliefDatumMetres: prev.reliefDatumMetres,
                reliefStrength: prev.reliefStrength,
                reliefUnitsPerMetre: prev.reliefUnitsPerMetre,
                buildingUpperLiftsByTile: prev.buildingUpperLiftsByTile,
                kitLiftsByTile: prev.kitLiftsByTile,
                activeKitTileKeys: prev.activeKitTileKeys,
                propGroundMetersByBatch: updatedPropGrounds ?? prev.propGroundMetersByBatch,
                drawnArchiveModelTiles: drawnArchiveModelTiles,
                archiveModelFootprints: archiveModelFootprints
            )
            lastPreparedPickState = updatedPick
            source.recordPickFrameState(updatedPick)
        }
    }

    private func resolveInstancedAsset(pool: InstancedBatchBufferPool,
                                       assetId: String,
                                       detailLevel: Int) -> InstancedAssetGPU? {
        if pool.cachedAssetVersion != instancedAssetRegistryVersion || pool.cachedAssetId != assetId {
            pool.cachedAssetVersion = instancedAssetRegistryVersion
            pool.cachedAssetId = assetId
            pool.cachedLod0Asset = instancedAssetsGPU[assetId]
            pool.cachedLod1Asset = instancedAssetsGPU["\(assetId)_lod1"]
        }
        if detailLevel >= 1, let lod1 = pool.cachedLod1Asset {
            return lod1
        }
        return pool.cachedLod0Asset
    }

    private func uploadTilePropCamerasToBuffer(ringSlot: Int) {
        let count = preparedTilePropCameras.count
        guard count > 0 else { return }
        let stride = Self.tilePropCameraStride
        let subSlots = Self.tilePropCameraSubSlots
        let ringCount = InstancedBatchBufferPool.ringCount
        if tilePropCameraBuffer == nil || tilePropCameraBufferCapacityPerRing < count {
            var nextCap = max(8, tilePropCameraBufferCapacityPerRing)
            while nextCap < count {
                nextCap *= 2
            }
            let totalBytes = ringCount * nextCap * subSlots * stride
            guard let buf = device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
                return
            }
            buf.label = "EndureTilePropCameras"
            tilePropCameraBuffer = buf
            tilePropCameraBufferCapacityPerRing = nextCap
        }
        guard let buf = tilePropCameraBuffer else { return }
        let basePtr = buf.contents()
        let ringByteOffset = ringSlot * tilePropCameraBufferCapacityPerRing * subSlots * stride
        let camSize = MemoryLayout<EndureKitCamera>.stride
        for i in 0..<count {
            let cache = preparedTilePropCameras[i]
            let entryBase = ringByteOffset + i * subSlots * stride
            var world = cache.worldCam
            memcpy(basePtr.advanced(by: entryBase), &world, camSize)
            if var nearCam = cache.nearShadowCam {
                memcpy(basePtr.advanced(by: entryBase + stride), &nearCam, camSize)
            }
            if var farCam = cache.farShadowCam {
                memcpy(basePtr.advanced(by: entryBase + 2 * stride), &farCam, camSize)
            }
        }
    }

    private func isSuppressedByTileBuildings(tile: (z: Int, x: Int, y: Int),
                                             input: EndureInstanceInput,
                                             snapshot: EndureWorldSnapshot) -> Bool {
        guard input.isLandmark == false else { return false }
        let instNorm = ImmersiveMapProjection.worldMercator(
            latitude: input.latitude * .pi / 180.0,
            longitude: input.longitude * .pi / 180.0
        )
        func hitsSpans(originLat: Double, originLng: Double, spans: [EndureBuildingPickSpan]) -> Bool {
            guard spans.isEmpty == false else { return false }
            let oLatRad = originLat * .pi / 180.0
            let oNorm = ImmersiveMapProjection.worldMercator(latitude: oLatRad, longitude: originLng * .pi / 180.0)
            let mPerNorm = 40_075_016.686 * max(abs(cos(oLatRad)), 1e-6)
            var dnx = instNorm.x - oNorm.x
            if dnx > 0.5 { dnx -= 1.0 } else if dnx < -0.5 { dnx += 1.0 }
            let eastM = Float(dnx * mPerNorm)
            let northM = Float((oNorm.y - instNorm.y) * mPerNorm)
            for s in spans {
                let minX = min(s.minMeters.x, s.maxMeters.x)
                let maxX = max(s.minMeters.x, s.maxMeters.x)
                let minZ = min(s.minMeters.z, s.maxMeters.z)
                let maxZ = max(s.minMeters.z, s.maxMeters.z)
                if eastM >= minX && eastM <= maxX && northM >= minZ && northM <= maxZ {
                    return true
                }
            }
            return false
        }
        for (k, bt) in snapshot.buildingTiles where bt.buildingPickSpans.isEmpty == false {
            if let pt = Self.parseTilePropKey(k), pt.z == tile.z && pt.x == tile.x && pt.y == tile.y {
                if hitsSpans(originLat: bt.tileLat, originLng: bt.tileLng, spans: bt.buildingPickSpans) {
                    return true
                }
            }
        }
        for kt in kitTiles.values where kt.buildingPickSpans.isEmpty == false {
            if kt.tile.z == tile.z && kt.tile.x == tile.x && kt.tile.y == tile.y {
                if hitsSpans(originLat: kt.tileLat, originLng: kt.tileLng, spans: kt.buildingPickSpans) {
                    return true
                }
            }
        }
        return false
    }

    private func buildTilePropStaticBatch(
        batch: EndureInstancedBatchPayload,
        tile: (z: Int, x: Int, y: Int),
        snapshot: EndureWorldSnapshot,
        flatState: FlatRenderState,
        groundPlacements: [PlaceTile],
        relief: GroundReliefFrame?,
        reliefActive: Bool,
        reliefStrength: Float,
        archiveModelFootprints: ArchiveModelFootprintIndex,
        footprintsSig: Int,
        buildingsSig: Int,
        reliefSig: Int
    ) -> TilePropStaticBatch {
        let center = Self.tileCenterGeo(z: tile.z, x: tile.x, y: tile.y)
        let tileLatRad = center.lat * .pi / 180.0
        let tileNorm = ImmersiveMapProjection.worldMercator(latitude: tileLatRad, longitude: center.lng * .pi / 180.0)
        let tileCos = max(abs(cos(tileLatRad)), 1e-6)
        let tileMPerNorm = 40_075_016.686 * tileCos
        let swapYZ = EndurePickMath.swapYZMatrix

        let partitioned = Self.partitionAndSortTileQuarters(tile: tile, instances: batch.instances, cap: Self.tilePropMaximumPerTile)
        var outQuarters: [TilePropQuarterGPU?] = Array(repeating: nil, count: 4)
        var records: [EndureInstanceRecord] = []

        for q in 0..<4 {
            let src = partitioned.quarters[q]
            guard src.isEmpty == false else { continue }
            records.removeAll(keepingCapacity: true)
            var minX: Float = .infinity, maxX: Float = -.infinity
            var minY: Float = .infinity, maxY: Float = -.infinity
            var minZ: Float = .infinity, maxZ: Float = -.infinity
            var maxScaleXZ: Float = 0.0
            var maxScaleY: Float = 0.0

            for input in src {
                if input.isLandmark == false && Self.shouldSuppressInstancedProp(
                    latitude: input.latitude,
                    longitude: input.longitude,
                    flatRenderPan: flatState.pan,
                    renderMapSize: flatState.renderMapSize,
                    archiveFootprints: archiveModelFootprints
                ) {
                    continue
                }
                if isSuppressedByTileBuildings(tile: tile, input: input, snapshot: snapshot) {
                    continue
                }

                let instLatRad = input.latitude * .pi / 180.0
                let instNorm = ImmersiveMapProjection.worldMercator(latitude: instLatRad, longitude: input.longitude * .pi / 180.0)
                let instCos = max(abs(cos(instLatRad)), 1e-6)
                var dnx = instNorm.x - tileNorm.x
                if dnx > 0.5 { dnx -= 1.0 } else if dnx < -0.5 { dnx += 1.0 }
                let eastM = dnx * tileMPerNorm
                let northM = (tileNorm.y - instNorm.y) * tileMPerNorm
                let scaleRatio = Float(tileCos / instCos)
                var upM = input.elevationMeters * Double(scaleRatio)
                if input.relativeToGround, reliefActive, let relief, relief.isActive, reliefStrength > 0.001 {
                    var gm = propGroundCache.sample(
                        latitude: input.latitude,
                        longitude: input.longitude,
                        placements: groundPlacements,
                        relief: relief
                    ) ?? 0
                    if input.clampSeaLevel { gm = max(0, gm) }
                    upM = Double(gm * reliefStrength) + input.elevationMeters * Double(scaleRatio)
                }

                let translation = matrix_float4x4(columns: (
                    SIMD4<Float>(1, 0, 0, 0),
                    SIMD4<Float>(0, 1, 0, 0),
                    SIMD4<Float>(0, 0, 1, 0),
                    SIMD4<Float>(Float(eastM), Float(upM), Float(northM), 1)
                ))
                let rotY = EndurePickMath.rotationY(input.yawRadians)
                let rotX = EndurePickMath.rotationX(input.pitchRadians)
                let rotZ = EndurePickMath.rotationZ(input.rollRadians)
                let scaleM = simd_float4x4(diagonal: SIMD4<Float>(
                    input.scale.x * scaleRatio,
                    input.scale.y * scaleRatio,
                    input.scale.z * scaleRatio,
                    1
                ))
                var localYUp = translation * rotY * rotX * rotZ * scaleM
                if let local = input.localMatrix {
                    localYUp = localYUp * local
                }
                let localZUp = swapYZ * localYUp * swapYZ
                let c0 = SIMD3<Float>(localZUp.columns.0.x, localZUp.columns.0.y, localZUp.columns.0.z)
                let c1 = SIMD3<Float>(localZUp.columns.1.x, localZUp.columns.1.y, localZUp.columns.1.z)
                let c2 = SIMD3<Float>(localZUp.columns.2.x, localZUp.columns.2.y, localZUp.columns.2.z)
                let det = simd_dot(c0, simd_cross(c1, c2))

                var flags: UInt32 = 0
                if input.isNightLit { flags |= EndureInstanceRecord.flagNightLit }
                if input.isLandmark { flags |= EndureInstanceRecord.flagLandmark }
                if det < 0 { flags |= EndureInstanceRecord.flagMirrored }
                if input.isHighlighted { flags |= EndureInstanceRecord.flagHighlighted }
                if input.hasWindFlex { flags |= EndureInstanceRecord.flagWindEnabled }

                records.append(EndureInstanceRecord(model: localZUp, tint: input.tint, flags: flags))
                let tx = localZUp.columns.3.x
                let ty = localZUp.columns.3.y
                let tz = localZUp.columns.3.z
                minX = min(minX, tx)
                maxX = max(maxX, tx)
                minY = min(minY, ty)
                maxY = max(maxY, ty)
                minZ = min(minZ, tz)
                maxZ = max(maxZ, tz)
                maxScaleXZ = max(maxScaleXZ, max(abs(input.scale.x), abs(input.scale.z)) * scaleRatio)
                maxScaleY = max(maxScaleY, abs(input.scale.y) * scaleRatio)
            }

            guard records.isEmpty == false else { continue }
            let byteCount = records.count * MemoryLayout<EndureInstanceRecord>.stride
            guard let buf = records.withUnsafeBytes({ raw -> MTLBuffer? in
                guard let base = raw.baseAddress else { return nil }
                return device.makeBuffer(bytes: base, length: byteCount, options: .storageModeShared)
            }) else {
                continue
            }
            buf.label = "EndureTileProp \(batch.batchKey) q\(q)"
            instancedBufferAllocationsTotal &+= 1

            let padXY = maxScaleXZ * 4.0
            outQuarters[q] = TilePropQuarterGPU(
                count: records.count,
                buffer: buf,
                aabbMin: SIMD3<Float>(minX - padXY, minY - padXY, minZ - 2.0),
                aabbMax: SIMD3<Float>(maxX + padXY, maxY + padXY, maxZ + maxScaleY * 12.0)
            )
        }

        instancedBatchRebuildsTotal &+= 1
        return TilePropStaticBatch(
            tile: tile,
            tileLat: center.lat,
            tileLng: center.lng,
            quarterStarts: partitioned.quarterStarts,
            quarters: outQuarters,
            builtBatchRevision: batch.revision,
            builtFootprintsSig: footprintsSig,
            builtBuildingsSig: buildingsSig,
            builtReliefSig: reliefSig
        )
    }

    private func prepareInstancedBatches(
        snapshot: EndureWorldSnapshot,
        frameContext: FrameContext,
        cameraLat: Double,
        cameraLng: Double,
        groundPlacements: [PlaceTile],
        relief: GroundReliefFrame?,
        reliefActive: Bool,
        reliefDatum: Float,
        reliefStrength: Float,
        reliefUnits: Float,
        archiveModelFootprints: ArchiveModelFootprintIndex
    ) -> [String: [Float]] {
        let flatState = frameContext.resolvedPresentation.flatRenderState
        let cameraUniform = frameContext.cameraUniform
        let viewFrustum = Frustum(pv: frameContext.cameraMatrices.projectionView)
        let shadowFrustum = frameContext.shadowFrameState.map { Frustum(pv: $0.casterCullingProjectionView) }
        let ringSlot = Int(frameCounter % UInt64(InstancedBatchBufferPool.ringCount))
        let detailLevel = Self.tilePropDetailLevel(zoom: frameContext.planningZoom)
        var fpHasher = Hasher()
        fpHasher.combine(archiveModelFootprints.boxes.count)
        for t in lastSeenDrawnArchiveTiles {
            fpHasher.combine(t.tileKey)
            fpHasher.combine(t.pickableModels.count)
        }
        let footprintsSig = fpHasher.finalize()
        let reliefSig: Int = reliefActive ? Int(reliefStrength * 1000.0) : 0

        // Prune buffer pools for removed instanced batches.
        for key in Array(instancedBatchPools.keys) where snapshot.instancedBatches[key] == nil {
            instancedBatchPools.removeValue(forKey: key)
        }

        propGroundCache.beginFrame(isReliefActive: reliefActive)
        var propGroundMetersByBatch: [String: [Float]] = [:]

        let anchorLat = cameraLat
        let anchorLng = cameraLng
        let anchorElev: Double = 0
        let batchTileU = Float(ImmersiveMapProjection.worldUnitsPerMeter(
            latitudeRadians: anchorLat * .pi / 180.0,
            renderMapSize: flatState.renderMapSize
        ))
        let safeBatchTileU = Double(max(batchTileU, 1e-9))
        let anchorWorldUniform = EndurePickMath.makeKitTileUniform(
            originLat: anchorLat,
            originLng: anchorLng,
            flatRenderPan: flatState.pan,
            renderMapSize: flatState.renderMapSize
        )
        let anchorWorldModel = anchorWorldUniform.model
        let swapYZ = EndurePickMath.swapYZMatrix

        // Pre-pass: compute per-tile building signatures ONCE per unique tile and per-tile total counts
        // for cross-batch maximumPerTile=4000 cap (zero String allocations!).
        tilePropTotalsScratch.removeAll(keepingCapacity: true)
        buildingsSignatureByTileScratch.removeAll(keepingCapacity: true)
        if buildingTileParsedKeys.count > snapshot.buildingTiles.count + 64 {
            buildingTileParsedKeys.removeAll(keepingCapacity: true)
        }
        for (k, bt) in snapshot.buildingTiles where bt.buildingPickSpans.isEmpty == false {
            let parsed: TilePropTileKey?
            if let cached = buildingTileParsedKeys[k] {
                parsed = cached
            } else {
                let pt = Self.parseTilePropKey(k).map { TilePropTileKey(z: $0.z, x: $0.x, y: $0.y) }
                buildingTileParsedKeys[k] = pt
                parsed = pt
            }
            if let tileKey = parsed {
                var h = Hasher()
                h.combine(k)
                h.combine(bt.revision)
                buildingsSignatureByTileScratch[tileKey, default: 0] ^= h.finalize()
            }
        }
        for (k, kt) in kitTiles where kt.buildingPickSpans.isEmpty == false {
            let tileKey = TilePropTileKey(z: kt.tile.z, x: kt.tile.x, y: kt.tile.y)
            var h = Hasher()
            h.combine(k)
            h.combine(kt.revision)
            buildingsSignatureByTileScratch[tileKey, default: 0] ^= h.finalize()
        }

        for batch in snapshot.instancedBatches.values where batch.instances.isEmpty == false {
            let pool: InstancedBatchBufferPool
            if let existing = instancedBatchPools[batch.batchKey] {
                pool = existing
            } else {
                pool = InstancedBatchBufferPool()
                instancedBatchPools[batch.batchKey] = pool
            }
            guard resolveInstancedAsset(pool: pool, assetId: batch.assetId, detailLevel: detailLevel) != nil else {
                continue
            }
            pool.updateBoundsIfNeeded(batch: batch)

            if let tileKey = pool.resolveParsedTileKey(batchKey: batch.batchKey), pool.maxDrawDistanceMeters <= 700.0 {
                let rawShare = Self.tilePropDensityShare(maxDrawDistanceMeters: pool.maxDrawDistanceMeters,
                                                         zoom: frameContext.planningZoom)
                if rawShare <= 0.0 && pool.staticTileProp == nil {
                    continue
                }
                let bSig = buildingsSignatureByTileScratch[tileKey] ?? 0
                let batchReliefSig = pool.hasRelativeToGround ? reliefSig : 0
                let needsBuild: Bool
                if let existing = pool.staticTileProp {
                    needsBuild = existing.builtBatchRevision != batch.revision
                        || existing.builtFootprintsSig != footprintsSig
                        || existing.builtBuildingsSig != bSig
                        || existing.builtReliefSig != batchReliefSig
                } else {
                    needsBuild = true
                }
                if needsBuild {
                    pool.staticTileProp = buildTilePropStaticBatch(
                        batch: batch,
                        tile: (z: tileKey.z, x: tileKey.x, y: tileKey.y),
                        snapshot: snapshot,
                        flatState: flatState,
                        groundPlacements: groundPlacements,
                        relief: relief,
                        reliefActive: reliefActive,
                        reliefStrength: reliefStrength,
                        archiveModelFootprints: archiveModelFootprints,
                        footprintsSig: footprintsSig,
                        buildingsSig: bSig,
                        reliefSig: batchReliefSig
                    )
                }
                if let st = pool.staticTileProp {
                    tilePropTotalsScratch[tileKey, default: 0] += st.totalInstances
                }
            }
        }

        for batch in snapshot.instancedBatches.values {
            guard batch.instances.isEmpty == false,
                  let pool = instancedBatchPools[batch.batchKey],
                  let asset = resolveInstancedAsset(pool: pool, assetId: batch.assetId, detailLevel: detailLevel) else {
                continue
            }

            // Static 4-quarter tile-prop path (ZERO per-frame GPU instance buffer rebuilds!)
            if let tileKey = pool.resolveParsedTileKey(batchKey: batch.batchKey), pool.maxDrawDistanceMeters <= 700.0 {
                let rawShare = Self.tilePropDensityShare(maxDrawDistanceMeters: pool.maxDrawDistanceMeters,
                                                         zoom: frameContext.planningZoom)
                guard rawShare > 0.0, let st = pool.staticTileProp else { continue }
                let tileTotal = tilePropTotalsScratch[tileKey] ?? 0
                let capScale: Float = tileTotal > Self.tilePropMaximumPerTile
                    ? Float(Self.tilePropMaximumPerTile) / Float(tileTotal)
                    : 1.0
                let effectiveShare = rawShare * capScale
                guard effectiveShare > 0.0 else { continue }

                // Shared per-tile TilePropCameraCache: compute tileModel, pvTile, eyeLocal,
                // lightPVTile AT MOST ONCE per unique (z, x, y, hasRelGround) tile per frame (<= 4)!
                let camKey = TilePropCameraKey(z: tileKey.z, x: tileKey.x, y: tileKey.y, hasRelativeToGround: pool.hasRelativeToGround)
                let camIdx: Int
                if let existingIdx = preparedTilePropCameraIndexByKey[camKey] {
                    camIdx = existingIdx
                } else {
                    var tileWorldUniform = EndurePickMath.makeKitTileUniform(
                        originLat: st.tileLat,
                        originLng: st.tileLng,
                        flatRenderPan: flatState.pan,
                        renderMapSize: flatState.renderMapSize
                    )
                    let originZ: Float = (reliefActive && pool.hasRelativeToGround && reliefStrength > 0.001 && reliefUnits > 0)
                        ? -reliefDatum * reliefStrength * reliefUnits
                        : 0.0
                    tileWorldUniform.model.columns.3.z = originZ
                    let tileModel = tileWorldUniform.model
                    let tileOriginWorld = SIMD3<Float>(tileWorldUniform.originAndScale.x, tileWorldUniform.originAndScale.y, originZ)
                    let tileUpm = tileWorldUniform.originAndScale.w
                    let invU: Float = tileUpm > 1e-9 ? (1.0 / tileUpm) : 1.0
                    let eyeLocal = (cameraUniform.eye - tileOriginWorld) * invU
                    let pvTile = cameraUniform.matrix * tileModel
                    let camPosLocal = SIMD4<Float>(eyeLocal.x, eyeLocal.y, eyeLocal.z, 1.0)
                    let worldCam = EndureKitCamera(
                        projectionView: pvTile,
                        cameraPos: camPosLocal,
                        lightProjectionView: tileModel
                    )
                    let nearLightPVTile = frameContext.shadowFrameState?.lightProjectionView(for: .near).map { $0 * tileModel }
                    let farLightPVTile = frameContext.shadowFrameState?.lightProjectionView(for: .far).map { $0 * tileModel }
                    let casterCullPVTile = frameContext.shadowFrameState.map { $0.casterCullingProjectionView * tileModel }
                    let nearShadowCam = nearLightPVTile.map {
                        EndureKitCamera(projectionView: pvTile, cameraPos: camPosLocal, lightProjectionView: $0)
                    }
                    let farShadowCam = farLightPVTile.map {
                        EndureKitCamera(projectionView: pvTile, cameraPos: camPosLocal, lightProjectionView: $0)
                    }
                    let stableId: UInt32
                    if let existingId = tilePropCameraIdByKey[camKey] {
                        stableId = existingId
                    } else {
                        stableId = nextTilePropCameraId
                        nextTilePropCameraId &+= 1
                        if nextTilePropCameraId == 0 { nextTilePropCameraId = 1 }
                        tilePropCameraIdByKey[camKey] = stableId
                    }
                    let cache = TilePropCameraCache(
                        id: stableId,
                        tileModel: tileModel,
                        tileOriginWorld: tileOriginWorld,
                        tileUnitsPerMeter: tileUpm,
                        eyeLocal: eyeLocal,
                        pvTile: pvTile,
                        worldCam: worldCam,
                        nearShadowCam: nearShadowCam,
                        farShadowCam: farShadowCam,
                        nearLightPVTile: nearLightPVTile,
                        farLightPVTile: farLightPVTile,
                        casterCullPVTile: casterCullPVTile
                    )
                    camIdx = preparedTilePropCameras.count
                    preparedTilePropCameras.append(cache)
                    preparedTilePropCameraIndexByKey[camKey] = camIdx
                }
                let camCache = preparedTilePropCameras[camIdx]
                let maxDistF = Float(pool.maxDrawDistanceMeters)
                let reliefPadM: Float = (reliefActive && pool.hasRelativeToGround) ? 250.0 : 0.0

                for q in 0..<4 {
                    guard let quarter = st.quarters[q], quarter.count > 0 else { continue }
                    guard Self.tileAABBWithinXYDistance(
                        eyeLocal: camCache.eyeLocal,
                        aabbMin: quarter.aabbMin,
                        aabbMax: quarter.aabbMax,
                        maxDrawDistanceMeters: maxDistF
                    ) else {
                        continue
                    }
                    let inView = Self.isTileAABBVisibleInClip(
                        pvTile: camCache.pvTile,
                        aabbMin: quarter.aabbMin,
                        aabbMax: quarter.aabbMax,
                        zPadMeters: reliefPadM
                    )
                    let inShadow: Bool
                    if let cullPV = camCache.casterCullPVTile {
                        inShadow = Self.isTileAABBVisibleInClip(
                            pvTile: cullPV,
                            aabbMin: quarter.aabbMin,
                            aabbMax: quarter.aabbMax,
                            zPadMeters: reliefPadM
                        )
                    } else if let nearPV = camCache.nearLightPVTile {
                        inShadow = Self.isTileAABBVisibleInClip(
                            pvTile: nearPV,
                            aabbMin: quarter.aabbMin,
                            aabbMax: quarter.aabbMax,
                            zPadMeters: reliefPadM
                        )
                    } else {
                        inShadow = false
                    }
                    if !inView && !inShadow {
                        continue
                    }
                    let drawn = Self.tilePropQuarterDrawnCount(quarterLen: quarter.count, share: effectiveShare)
                    if drawn > 0 {
                        let drawItem = PreparedInstancedBatch(
                            asset: asset,
                            instanceBuffer: quarter.buffer,
                            instanceCount: drawn,
                            texSortId: asset.texSortId,
                            meshId: asset.meshId,
                            tileCamId: camCache.id,
                            tileCameraIndex: camIdx
                        )
                        if inView {
                            preparedInstancedDraws.append(drawItem)
                        }
                        if inShadow {
                            preparedInstancedShadowDraws.append(drawItem)
                        }
                    }
                }
                continue
            }

            // 2a. Non-tile / landmark zoom prefix-thinning early-out.
            let share = Self.propDensityShare(maxDrawDistanceMeters: pool.maxDrawDistanceMeters,
                                              zoom: frameContext.planningZoom)
            let prefixCount = Self.propThinnedCount(instanceCount: batch.instances.count, share: share)
            guard prefixCount > 0 else { continue }

            // 2b. Fast per-tile bounding-sphere horizontal distance & frustum early-out.
            if pool.boundingRadiusMeters.isFinite {
                let centerXY = ImmersiveMapProjection.flatWorldPosition(
                    latitude: pool.centerLat * .pi / 180.0,
                    longitude: pool.centerLng * .pi / 180.0,
                    flatRenderPan: flatState.pan,
                    renderMapSize: flatState.renderMapSize
                )
                let horizDistM = hypot(Double(centerXY.x) - Double(cameraUniform.eye.x),
                                       Double(centerXY.y) - Double(cameraUniform.eye.y)) / safeBatchTileU
                if horizDistM - pool.boundingRadiusMeters > pool.maxDrawDistanceMeters {
                    continue
                }
                let centerUpm = ImmersiveMapProjection.worldUnitsPerMeter(
                    latitudeRadians: pool.centerLat * .pi / 180.0,
                    renderMapSize: flatState.renderMapSize
                )
                let centerZ: Float
                if pool.hasRelativeToGround, let relief, relief.isActive, reliefStrength > 0.001, reliefUnits > 0 {
                    let gM = propGroundCache.sample(
                        latitude: pool.centerLat,
                        longitude: pool.centerLng,
                        placements: groundPlacements,
                        relief: relief
                    ) ?? reliefDatum
                    centerZ = (gM - reliefDatum) * reliefStrength * reliefUnits + Float(pool.centerElevM * centerUpm)
                } else if reliefActive, reliefStrength > 0.001, reliefUnits > 0 {
                    centerZ = (Float(pool.centerElevM) - reliefDatum) * reliefStrength * reliefUnits
                } else {
                    centerZ = Float(pool.centerElevM * centerUpm)
                }
                let reliefPadM: Double = (reliefActive && pool.hasRelativeToGround) ? 250.0 : 0.0
                let sphereCenter = SIMD3<Float>(centerXY.x, centerXY.y, centerZ)
                let sphereRadiusWorld = Float((pool.boundingRadiusMeters + pool.halfElevSpanM + reliefPadM) * centerUpm)
                let inView = viewFrustum.isSphereVisible(center: sphereCenter, radius: sphereRadiusWorld)
                let inShadow = shadowFrustum?.isSphereVisible(center: sphereCenter, radius: sphereRadiusWorld) ?? false
                if !inView && !inShadow {
                    continue
                }
            }

            instancedRecordsScratch.removeAll(keepingCapacity: true)
            if instancedRecordsScratch.capacity < prefixCount {
                instancedRecordsScratch.reserveCapacity(prefixCount)
            }
            var sampledGrounds: [Float]? = nil

            for idx in 0..<prefixCount {
                let input = batch.instances[idx]
                if Self.shouldSuppressInstancedProp(latitude: input.latitude,
                                                    longitude: input.longitude,
                                                    flatRenderPan: flatState.pan,
                                                    renderMapSize: flatState.renderMapSize,
                                                    archiveFootprints: archiveModelFootprints) {
                    continue
                }
                let overrideUpMeters: Double?
                if input.relativeToGround {
                    if let relief, relief.isActive, reliefStrength > 0.001, reliefUnits > 0 {
                        var groundM = propGroundCache.sample(
                            latitude: input.latitude,
                            longitude: input.longitude,
                            placements: groundPlacements,
                            relief: relief
                        ) ?? reliefDatum
                        if sampledGrounds == nil {
                            sampledGrounds = Array(repeating: reliefDatum, count: batch.instances.count)
                        }
                        sampledGrounds?[idx] = groundM
                        if input.clampSeaLevel {
                            groundM = max(0, groundM)
                        }
                        let instTileU = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                            latitudeRadians: input.latitude * .pi / 180.0,
                            renderMapSize: flatState.renderMapSize
                        ))
                        let targetWorldZ = Double(groundM - reliefDatum) * Double(reliefStrength) * Double(reliefUnits)
                            + input.elevationMeters * Double(instTileU)
                        overrideUpMeters = targetWorldZ / safeBatchTileU
                    } else {
                        overrideUpMeters = input.elevationMeters
                    }
                } else if reliefActive, reliefStrength > 0.001, reliefUnits > 0 {
                    let targetWorldZ = (input.elevationMeters - Double(reliefDatum)) * Double(reliefStrength) * Double(reliefUnits)
                    overrideUpMeters = targetWorldZ / safeBatchTileU
                } else {
                    overrideUpMeters = nil
                }

                let (localYUpModel, distM) = EndurePickMath.makeInstanceMatrix(
                    input: input,
                    anchorLat: anchorLat,
                    anchorLng: anchorLng,
                    anchorElevationMeters: anchorElev,
                    cameraLat: cameraLat,
                    cameraLng: cameraLng,
                    overrideUpMeters: overrideUpMeters
                )
                if input.maxDistanceMeters > 0 && distM > input.maxDistanceMeters {
                    continue
                }
                // Conjugate Y-up local matrix by swapYZ (S * M * S) into Z-up local metres,
                // then transform straight into flat Z-up render world for endure_kits.metal.
                let localZUpModel = swapYZ * localYUpModel * swapYZ
                let worldModel = anchorWorldModel * localZUpModel
                let c0 = SIMD3<Float>(localZUpModel.columns.0.x, localZUpModel.columns.0.y, localZUpModel.columns.0.z)
                let c1 = SIMD3<Float>(localZUpModel.columns.1.x, localZUpModel.columns.1.y, localZUpModel.columns.1.z)
                let c2 = SIMD3<Float>(localZUpModel.columns.2.x, localZUpModel.columns.2.y, localZUpModel.columns.2.z)
                let det = simd_dot(c0, simd_cross(c1, c2))

                var flags: UInt32 = 0
                if input.isNightLit { flags |= EndureInstanceRecord.flagNightLit }
                if input.isLandmark { flags |= EndureInstanceRecord.flagLandmark }
                if det < 0 { flags |= EndureInstanceRecord.flagMirrored }
                if input.isHighlighted { flags |= EndureInstanceRecord.flagHighlighted }
                if input.hasWindFlex { flags |= EndureInstanceRecord.flagWindEnabled }

                instancedRecordsScratch.append(EndureInstanceRecord(model: worldModel, tint: input.tint, flags: flags))
            }
            if let sampledGrounds {
                propGroundMetersByBatch[batch.batchKey] = sampledGrounds
            }
            guard instancedRecordsScratch.isEmpty == false else { continue }
            guard let instBuffer = pool.acquireBuffer(
                device: device,
                slot: ringSlot,
                requiredCount: instancedRecordsScratch.count,
                label: "EndureInstBatch \(batch.batchKey)",
                onAllocate: { self.instancedBufferAllocationsTotal &+= 1 }
            ) else {
                continue
            }
            let byteCount = instancedRecordsScratch.count * MemoryLayout<EndureInstanceRecord>.stride
            instancedRecordsScratch.withUnsafeBytes { src in
                if let base = src.baseAddress, byteCount > 0 {
                    memcpy(instBuffer.contents(), base, byteCount)
                }
            }
            let drawItem = PreparedInstancedBatch(
                asset: asset,
                instanceBuffer: instBuffer,
                instanceCount: instancedRecordsScratch.count,
                texSortId: asset.texSortId,
                meshId: asset.meshId,
                tileCamId: 0,
                tileCameraIndex: -1
            )
            preparedInstancedDraws.append(drawItem)
            if frameContext.shadowFrameState != nil {
                preparedInstancedShadowDraws.append(drawItem)
            }
        }
        let drawSort: (PreparedInstancedBatch, PreparedInstancedBatch) -> Bool = { a, b in
            if a.texSortId != b.texSortId { return a.texSortId < b.texSortId }
            if a.meshId != b.meshId { return a.meshId < b.meshId }
            return a.tileCamId < b.tileCamId
        }
        preparedInstancedDraws.sort(by: drawSort)
        preparedInstancedShadowDraws.sort(by: drawSort)
        currentTilePropCameraRingSlot = ringSlot
        uploadTilePropCamerasToBuffer(ringSlot: ringSlot)
        propGroundCache.endFrame()
        return propGroundMetersByBatch
    }

    func contributePassAvailability(settings _: ImmersiveMapSettings,
                                    builder: inout RenderPassAvailabilityBuilder) {
        if needsSceneModelsLayer {
            builder.sceneModelsEnabled = true
        }
        if needsAppLayersLayer {
            builder.appLayersEnabled = true
        }
    }

    func encode(layer: RenderLayer, encoder: MTLRenderCommandEncoder, frameContext: FrameContext) {
        guard frameContext.renderSurfaceMode == .flat else { return }

        switch layer {
        case .shadowCasters, .farShadowCasters:
            guard let slot = ShadowCascadeSlot(casterLayer: layer),
                  let lightPV = frameContext.shadowFrameState?.lightProjectionView(for: slot) else {
                return
            }
            encodeShadowCasters(encoder: encoder,
                                slot: slot,
                                lightProjectionView: lightPV,
                                cameraUniform: frameContext.cameraUniform)

        case .buildingExtrusion:
            encodeOpaqueStandingGeometry(encoder: encoder, frameContext: frameContext)

        case .sceneModels:
            encodeTranslucentAndOverlayGeometry(encoder: encoder, frameContext: frameContext)

        case .appLayers:
            encodeAppLayerOverlays(encoder: encoder, frameContext: frameContext)

        default:
            return
        }
    }

    // MARK: - Shadow Casters

    private func encodeShadowCasters(encoder: MTLRenderCommandEncoder,
                                     slot: ShadowCascadeSlot,
                                     lightProjectionView: matrix_float4x4,
                                     cameraUniform: CameraUniform) {
        guard preparedBuildingDraws.isEmpty == false
                || preparedInstancedShadowDraws.isEmpty == false
                || preparedKitTileDraws.isEmpty == false else {
            return
        }
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)
        encoder.setDepthStencilState(resources.shadowDepthState)
        encoder.setDepthClipMode(.clamp)

        var cam = EndureBuildingCamera(
            projectionView: cameraUniform.matrix,
            cameraPos: SIMD4<Float>(cameraUniform.eye.x, cameraUniform.eye.y, cameraUniform.eye.z, currentMetersPerUnit),
            lightProjectionView: lightProjectionView
        )

        if preparedBuildingDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.buildingShadowPipeline)
            encoder.setVertexBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
            for item in preparedBuildingDraws {
                guard let idxBuf = item.tile.opaqueIndexBuffer, item.tile.opaqueIndexCount > 0 else { continue }
                var tileUniform = item.tileUniform
                var reliefUniforms = item.reliefUniforms
                var liftBufSize = UInt32(item.liftBuffer.length)
                encoder.setVertexBuffer(item.tile.vertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&tileUniform, length: MemoryLayout<EndureBuildingTile>.stride, index: 3)
                encoder.setVertexBuffer(item.liftBuffer, offset: 0, index: 4)
                encoder.setVertexBytes(&reliefUniforms, length: MemoryLayout<EndureBuildingReliefUniforms>.stride, index: 5)
                encoder.setVertexBytes(&liftBufSize, length: MemoryLayout<UInt32>.stride, index: 6)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: item.tile.opaqueIndexCount,
                                              indexType: .uint32,
                                              indexBuffer: idxBuf,
                                              indexBufferOffset: 0)
            }
        }

        if preparedKitTileDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.kitTileShadowPipeline)
            encoder.setVertexBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
            let instanceStride = MemoryLayout<EndureKitTileInstance>.stride
            for item in preparedKitTileDraws {
                var tileUniform = item.uniform
                var reliefUniforms = item.reliefUniforms
                encoder.setVertexBytes(&tileUniform, length: MemoryLayout<EndureKitTileUniform>.stride, index: 3)
                encoder.setVertexBytes(&reliefUniforms, length: MemoryLayout<EndureKitReliefUniforms>.stride, index: 4)
                encoder.setVertexTexture(item.reliefTexture, index: 0)
                for (rangeIndex, drawnCount) in item.thinnedRanges {
                    guard item.tile.ranges.indices.contains(rangeIndex) else { continue }
                    let range = item.tile.ranges[rangeIndex]
                    guard drawnCount > 0,
                          range.firstInstance >= 0,
                          range.firstInstance + drawnCount <= item.tile.instanceCount,
                          let module = kitModules[range.moduleKey] else {
                        continue
                    }
                    encoder.setVertexBuffer(module.buffer, offset: module.vertexOffset, index: 0)
                    encoder.setVertexBuffer(item.tile.instanceBuffer,
                                            offset: range.firstInstance * instanceStride,
                                            index: 1)
                    if module.stdIndexCount > 0 {
                        encoder.drawIndexedPrimitives(type: .triangle,
                                                      indexCount: module.stdIndexCount,
                                                      indexType: .uint32,
                                                      indexBuffer: module.buffer,
                                                      indexBufferOffset: module.stdIndexOffset,
                                                      instanceCount: drawnCount)
                    }
                    if module.nightIndexCount > 0 {
                        encoder.drawIndexedPrimitives(type: .triangle,
                                                      indexCount: module.nightIndexCount,
                                                      indexType: .uint32,
                                                      indexBuffer: module.buffer,
                                                      indexBufferOffset: module.nightIndexOffset,
                                                      instanceCount: drawnCount)
                    }
                }
            }
        }

        if preparedInstancedShadowDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.instancedShadowPipeline)
            var env = currentEnvUniforms
            encoder.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
            var lastMeshId: UInt32 = .max
            var lastTileCamId: UInt32 = .max - 1
            for batch in preparedInstancedShadowDraws {
                if batch.tileCamId != lastTileCamId {
                    if batch.tileCameraIndex >= 0,
                       batch.tileCameraIndex < preparedTilePropCameras.count,
                       let camBuf = tilePropCameraBuffer,
                       (slot == .near ? preparedTilePropCameras[batch.tileCameraIndex].nearShadowCam != nil : preparedTilePropCameras[batch.tileCameraIndex].farShadowCam != nil) {
                        let subSlot = (slot == .near) ? 1 : 2
                        let slotOffset = ((currentTilePropCameraRingSlot * tilePropCameraBufferCapacityPerRing + batch.tileCameraIndex)
                            * Self.tilePropCameraSubSlots + subSlot) * Self.tilePropCameraStride
                        encoder.setVertexBuffer(camBuf, offset: slotOffset, index: 2)
                    } else {
                        var drawCam: EndureKitCamera
                        if batch.tileCameraIndex >= 0 && batch.tileCameraIndex < preparedTilePropCameras.count {
                            let cache = preparedTilePropCameras[batch.tileCameraIndex]
                            if let cached = (slot == .near ? cache.nearShadowCam : cache.farShadowCam) {
                                drawCam = cached
                            } else {
                                drawCam = EndureKitCamera(
                                    projectionView: cache.pvTile,
                                    cameraPos: SIMD4<Float>(cache.eyeLocal.x, cache.eyeLocal.y, cache.eyeLocal.z, 1.0),
                                    lightProjectionView: lightProjectionView * cache.tileModel
                                )
                            }
                        } else {
                            drawCam = cam
                        }
                        encoder.setVertexBytes(&drawCam, length: MemoryLayout<EndureKitCamera>.stride, index: 2)
                    }
                    lastTileCamId = batch.tileCamId
                }
                if batch.meshId != lastMeshId {
                    encoder.setVertexBuffer(batch.asset.vertexBuffer, offset: 0, index: 0)
                    lastMeshId = batch.meshId
                }
                var instBufSize = UInt32(batch.instanceBuffer.length)
                encoder.setVertexBuffer(batch.instanceBuffer, offset: 0, index: 4)
                encoder.setVertexBytes(&instBufSize, length: MemoryLayout<UInt32>.stride, index: 5)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: batch.asset.indexCount,
                                              indexType: .uint32,
                                              indexBuffer: batch.asset.indexBuffer,
                                              indexBufferOffset: 0,
                                              instanceCount: batch.instanceCount)
            }
        }

        encoder.setDepthClipMode(.clip)
    }

    // MARK: - World Pass: Opaque Buildings & Instanced Kits/Props/Landmarks

    private func encodeOpaqueStandingGeometry(encoder: MTLRenderCommandEncoder,
                                              frameContext: FrameContext) {
        guard preparedBuildingDraws.isEmpty == false
                || preparedInstancedDraws.isEmpty == false
                || preparedKitTileDraws.isEmpty == false else {
            return
        }

        var env = currentEnvUniforms
        let cameraUniform = frameContext.cameraUniform
        var cam = EndureBuildingCamera(
            projectionView: cameraUniform.matrix,
            cameraPos: SIMD4<Float>(cameraUniform.eye.x, cameraUniform.eye.y, cameraUniform.eye.z, currentMetersPerUnit),
            lightProjectionView: matrix_identity_float4x4
        )

        // Raise surfaceMaskBit (0x80) so flat roads & horizon ground haze skip standing geometry.
        encoder.setDepthStencilState(resources.surfaceMaskState)
        encoder.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)

        if preparedBuildingDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.buildingPipeline)
            encoder.setVertexBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
            encoder.setFragmentBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 0)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
            encoder.setFragmentTexture(paletteTexture ?? resources.fallbackWhiteTexture, index: 0)
            encoder.setFragmentTexture(facadeAtlasTexture ?? resources.fallbackFacadeTexture, index: 1)

            for item in preparedBuildingDraws {
                guard let idxBuf = item.tile.opaqueIndexBuffer, item.tile.opaqueIndexCount > 0 else { continue }
                var tileUniform = item.tileUniform
                var reliefUniforms = item.reliefUniforms
                var liftBufSize = UInt32(item.liftBuffer.length)
                encoder.setVertexBuffer(item.tile.vertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&tileUniform, length: MemoryLayout<EndureBuildingTile>.stride, index: 3)
                encoder.setVertexBuffer(item.liftBuffer, offset: 0, index: 4)
                encoder.setVertexBytes(&reliefUniforms, length: MemoryLayout<EndureBuildingReliefUniforms>.stride, index: 5)
                encoder.setVertexBytes(&liftBufSize, length: MemoryLayout<UInt32>.stride, index: 6)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: item.tile.opaqueIndexCount,
                                              indexType: .uint32,
                                              indexBuffer: idxBuf,
                                              indexBufferOffset: 0)
            }
        }

        if preparedKitTileDraws.isEmpty == false {
            encoder.setVertexBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
            encoder.setFragmentBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 0)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)

            let instanceStride = MemoryLayout<EndureKitTileInstance>.stride
            var boundPaletteId: String?
            var currentPipelineIsNight: Bool?

            for item in preparedKitTileDraws {
                var tileUniform = item.uniform
                var reliefUniforms = item.reliefUniforms
                encoder.setVertexBytes(&tileUniform, length: MemoryLayout<EndureKitTileUniform>.stride, index: 3)
                encoder.setVertexBytes(&reliefUniforms, length: MemoryLayout<EndureKitReliefUniforms>.stride, index: 4)
                encoder.setVertexTexture(item.reliefTexture, index: 0)
                for (rangeIndex, drawnCount) in item.thinnedRanges {
                    guard item.tile.ranges.indices.contains(rangeIndex) else { continue }
                    let range = item.tile.ranges[rangeIndex]
                    guard drawnCount > 0,
                          range.firstInstance >= 0,
                          range.firstInstance + drawnCount <= item.tile.instanceCount,
                          let module = kitModules[range.moduleKey] else {
                        continue
                    }

                    if boundPaletteId != module.paletteId {
                        boundPaletteId = module.paletteId
                        let tex = kitPalettes[module.paletteId]?.texture ?? resources.fallbackKitPaletteTexture
                        encoder.setFragmentTexture(tex, index: 0)
                    }

                    encoder.setVertexBuffer(module.buffer, offset: module.vertexOffset, index: 0)
                    encoder.setVertexBuffer(item.tile.instanceBuffer,
                                            offset: range.firstInstance * instanceStride,
                                            index: 1)

                    if module.stdIndexCount > 0 {
                        if currentPipelineIsNight != false {
                            encoder.setRenderPipelineState(resources.kitTilePipeline)
                            currentPipelineIsNight = false
                        }
                        encoder.drawIndexedPrimitives(type: .triangle,
                                                      indexCount: module.stdIndexCount,
                                                      indexType: .uint32,
                                                      indexBuffer: module.buffer,
                                                      indexBufferOffset: module.stdIndexOffset,
                                                      instanceCount: drawnCount)
                    }

                    if module.nightIndexCount > 0 {
                        if currentPipelineIsNight != true {
                            encoder.setRenderPipelineState(resources.kitTileNightPipeline)
                            currentPipelineIsNight = true
                        }
                        encoder.drawIndexedPrimitives(type: .triangle,
                                                      indexCount: module.nightIndexCount,
                                                      indexType: .uint32,
                                                      indexBuffer: module.buffer,
                                                      indexBufferOffset: module.nightIndexOffset,
                                                      instanceCount: drawnCount)
                    }
                }
            }
        }

        if preparedInstancedDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.instancedPipeline)
            encoder.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)

            var lastTexId: UInt32 = .max
            var lastMeshId: UInt32 = .max
            var lastTileCamId: UInt32 = .max - 1

            for batch in preparedInstancedDraws {
                if batch.texSortId != lastTexId {
                    encoder.setFragmentTexture(batch.asset.texture ?? resources.fallbackWhiteTexture, index: 0)
                    lastTexId = batch.texSortId
                }
                if batch.meshId != lastMeshId {
                    encoder.setVertexBuffer(batch.asset.vertexBuffer, offset: 0, index: 0)
                    lastMeshId = batch.meshId
                }
                if batch.tileCamId != lastTileCamId {
                    if batch.tileCameraIndex >= 0,
                       batch.tileCameraIndex < preparedTilePropCameras.count,
                       let camBuf = tilePropCameraBuffer {
                        let slotOffset = (currentTilePropCameraRingSlot * tilePropCameraBufferCapacityPerRing + batch.tileCameraIndex)
                            * Self.tilePropCameraSubSlots * Self.tilePropCameraStride
                        encoder.setVertexBuffer(camBuf, offset: slotOffset, index: 2)
                        encoder.setFragmentBuffer(camBuf, offset: slotOffset, index: 0)
                    } else {
                        var drawCam: EndureKitCamera
                        if batch.tileCameraIndex >= 0 && batch.tileCameraIndex < preparedTilePropCameras.count {
                            drawCam = preparedTilePropCameras[batch.tileCameraIndex].worldCam
                        } else {
                            drawCam = cam
                        }
                        encoder.setVertexBytes(&drawCam, length: MemoryLayout<EndureKitCamera>.stride, index: 2)
                        encoder.setFragmentBytes(&drawCam, length: MemoryLayout<EndureKitCamera>.stride, index: 0)
                    }
                    lastTileCamId = batch.tileCamId
                }
                var instBufSize = UInt32(batch.instanceBuffer.length)
                encoder.setVertexBuffer(batch.instanceBuffer, offset: 0, index: 4)
                encoder.setVertexBytes(&instBufSize, length: MemoryLayout<UInt32>.stride, index: 5)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: batch.asset.indexCount,
                                              indexType: .uint32,
                                              indexBuffer: batch.asset.indexBuffer,
                                              indexBufferOffset: 0,
                                              instanceCount: batch.instanceCount)
            }
        }

        encoder.setCullMode(.none)
        encoder.setDepthStencilState(depthDisabledState)
    }

    // MARK: - World Pass: Contact AO, Draped Routes, Overlay Volumes, Weather

    private func encodeTranslucentAndOverlayGeometry(encoder: MTLRenderCommandEncoder,
                                                     frameContext: FrameContext) {
        guard needsSceneModelsLayer else { return }

        var env = currentEnvUniforms
        let cameraUniform = frameContext.cameraUniform

        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)
        encoder.setDepthStencilState(resources.depthReadOnlyState)

        // 1. Contact-shadow AO rings (slope-hugging via vertex displacement sampling).
        let hasContacts = preparedBuildingDraws.contains { $0.tile.contactIndexBuffer != nil && $0.tile.contactIndexCount > 0 }
        if hasContacts {
            encoder.setRenderPipelineState(resources.contactPipeline)
            var cam = EndureBuildingCamera(
                projectionView: cameraUniform.matrix,
                cameraPos: SIMD4<Float>(cameraUniform.eye.x, cameraUniform.eye.y, cameraUniform.eye.z, currentMetersPerUnit),
                lightProjectionView: matrix_identity_float4x4
            )
            encoder.setVertexBytes(&cam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
            for item in preparedBuildingDraws {
                guard let contactIdx = item.tile.contactIndexBuffer, item.tile.contactIndexCount > 0 else { continue }
                var tileUniform = item.tileUniform
                var reliefUniforms = item.reliefUniforms
                encoder.setVertexBuffer(item.tile.vertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&tileUniform, length: MemoryLayout<EndureBuildingTile>.stride, index: 3)
                encoder.setVertexBytes(&reliefUniforms, length: MemoryLayout<EndureBuildingReliefUniforms>.stride, index: 4)
                encoder.setVertexTexture(item.reliefTexture, index: 0)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: item.tile.contactIndexCount,
                                              indexType: .uint32,
                                              indexBuffer: contactIdx,
                                              indexBufferOffset: 0)
            }
        }

        encoder.setDepthStencilState(depthDisabledState)
    }

    // MARK: - World Pass (.appLayers): Ground/Water Detail, Routes, Volumes, Weather & User Location Puck

    private func encodeAppLayerOverlays(encoder: MTLRenderCommandEncoder,
                                        frameContext: FrameContext) {
        guard needsAppLayersLayer else { return }

        var env = currentEnvUniforms
        encoder.setFrontFacing(.counterClockwise)
        encoder.setCullMode(.none)

        // 1. 4-regime water + ground-detail fills/sidewalks/kerbs/road markings.
        // Rendered in `.appLayers` (after `.flatMapRoads`) with negative depth bias matching
        // Core `subsystem.rs:1702 & 4944`, so basemap road ribbons never occlude markings in
        // flat mode while buildings & scene models still occlude ground behind them.
        if preparedWaterDraws.isEmpty == false {
            let cameraUniform = frameContext.cameraUniform
            var waterCam = EndureWaterCamera(
                projectionView: cameraUniform.matrix,
                cameraPos: SIMD4<Float>(cameraUniform.eye.x, cameraUniform.eye.y, cameraUniform.eye.z, currentMetersPerUnit)
            )

            encoder.setDepthStencilState(resources.depthReadOnlyState)
            encoder.setDepthBias(-1, slopeScale: -1, clamp: 0)
            encoder.setRenderPipelineState(resources.waterPipeline)
            encoder.setVertexBytes(&waterCam, length: MemoryLayout<EndureWaterCamera>.stride, index: 2)
            encoder.setFragmentBytes(&waterCam, length: MemoryLayout<EndureWaterCamera>.stride, index: 0)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)

            for item in preparedWaterDraws {
                var tileUniform = item.tileUniform
                var reliefUniforms = item.reliefUniforms
                encoder.setVertexBuffer(item.water.vertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&tileUniform, length: MemoryLayout<EndureWaterTile>.stride, index: 3)
                encoder.setVertexBytes(&reliefUniforms, length: MemoryLayout<EndureWaterReliefUniforms>.stride, index: 4)
                encoder.setVertexTexture(item.reliefTexture, index: 0)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: item.water.indexCount,
                                              indexType: .uint32,
                                              indexBuffer: item.water.indexBuffer,
                                              indexBufferOffset: 0)
            }
            encoder.setDepthBias(0, slopeScale: 0, clamp: 0)
        }

        // 2. Terrain-draped 3D route ribbons, 3D overlay volumes, and GPU weather in `.appLayers`
        // (after `.flatMapRoads`, matching Core `subsystem.rs:4855`) so flat roads never overdraw them.
        encoder.setDepthStencilState(resources.depthReadOnlyState)

        if preparedRouteDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.routePipeline)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
            for item in preparedRouteDraws {
                var overlayCam = item.camera
                encoder.setVertexBuffer(item.route.vertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 2)
                encoder.setFragmentBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 0)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: item.route.indexCount,
                                              indexType: .uint32,
                                              indexBuffer: item.route.indexBuffer,
                                              indexBufferOffset: 0)
            }
        }

        if let volumeDraw = preparedVolumeDraw {
            encoder.setRenderPipelineState(resources.volumePipeline)
            var overlayCam = volumeDraw.camera
            encoder.setVertexBuffer(volumeDraw.volume.vertexBuffer, offset: 0, index: 0)
            encoder.setVertexBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 2)
            encoder.setFragmentBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 0)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
            encoder.drawIndexedPrimitives(type: .triangle,
                                          indexCount: volumeDraw.volume.indexCount,
                                          indexType: .uint32,
                                          indexBuffer: volumeDraw.volume.indexBuffer,
                                          indexBufferOffset: 0)
        }

        if var weatherCam = preparedWeatherCamera, let weather = currentSnapshot?.weather {
            if weather.cloudCover > 0.02 {
                encoder.setRenderPipelineState(resources.cloudsPipeline)
                encoder.setVertexBuffer(resources.cloudDomeVertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&weatherCam, length: MemoryLayout<EndureWeatherCamera>.stride, index: 2)
                encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 0)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: resources.cloudDomeIndexCount,
                                              indexType: .uint16,
                                              indexBuffer: resources.cloudDomeIndexBuffer,
                                              indexBufferOffset: 0)
            }

            if weather.precipMode != .none && weather.precipIntensity > 0.01 {
                encoder.setRenderPipelineState(resources.precipPipeline)
                encoder.setVertexBytes(&weatherCam, length: MemoryLayout<EndureWeatherCamera>.stride, index: 2)
                encoder.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: 3600)
            }

            if let lightningBuf = preparedLightningBuffer, preparedLightningVertexCount >= 2 {
                encoder.setRenderPipelineState(resources.lightningPipeline)
                encoder.setVertexBuffer(lightningBuf, offset: 0, index: 0)
                encoder.setVertexBytes(&weatherCam, length: MemoryLayout<EndureWeatherCamera>.stride, index: 2)
                encoder.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
                encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: preparedLightningVertexCount)
            }
        }

        encoder.setDepthStencilState(depthDisabledState)

        // 3. Secondary MVT route polylines + white selection glow underlays.
        if preparedMvtRouteDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.routePipeline)
            encoder.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
            for item in preparedMvtRouteDraws {
                var overlayCam = item.camera
                encoder.setVertexBuffer(item.route.vertexBuffer, offset: 0, index: 0)
                encoder.setVertexBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 2)
                encoder.setFragmentBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 0)
                encoder.drawIndexedPrimitives(type: .triangle,
                                              indexCount: item.route.indexCount,
                                              indexType: .uint32,
                                              indexBuffer: item.route.indexBuffer,
                                              indexBufferOffset: 0)
            }
        }

        // 4. Apple-Maps-style user location accuracy circle, compass heading cone & blue dot.
        if preparedUserLocationDraws.isEmpty == false {
            encoder.setRenderPipelineState(resources.userLocationPipeline)
            for var uniforms in preparedUserLocationDraws {
                encoder.setVertexBytes(&uniforms, length: MemoryLayout<EndureUserLocationUniforms>.stride, index: 0)
                encoder.setFragmentBytes(&uniforms, length: MemoryLayout<EndureUserLocationUniforms>.stride, index: 0)
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            }
        }
    }

    // MARK: - GPU Cache Synchronization

    private func syncTextures(_ payload: EndureTextureUploadPayload?) {
        guard let payload else {
            if paletteTexture != nil || facadeAtlasTexture != nil || texturesGpuBytes != 0 {
                paletteTexture = nil
                facadeAtlasTexture = nil
                texturesRevision = 0
                texturesGpuBytes = 0
            }
            return
        }
        guard payload.revision != texturesRevision else { return }
        texturesRevision = payload.revision
        paletteTexture = EndureSharedResources.makeSRGBRGBA8Texture(
            device: device,
            data: payload.paletteRGBA,
            width: payload.paletteSize.0,
            height: payload.paletteSize.1,
            label: "EndurePaletteTexture"
        )
        let facadeMip = EndureSharedResources.makeSRGBStraightAlphaMipmappedTexture(
            device: device,
            data: payload.facadeAtlasRGBA,
            width: payload.facadeSize.0,
            height: payload.facadeSize.1,
            label: "EndureFacadeAtlasTexture"
        )
        facadeAtlasTexture = facadeMip?.texture
        texturesGpuBytes = (paletteTexture != nil ? payload.paletteSize.0 * payload.paletteSize.1 * 4 : 0)
            + (facadeMip?.byteSize ?? 0)
    }

    private func syncBuildingTiles(_ payloads: [String: EndureProceduralBuildingTilePayload]) {
        // Evict removed tiles.
        for key in Array(buildingTilesGPU.keys) where payloads[key] == nil {
            buildingTilesGPU.removeValue(forKey: key)
        }
        // Upload new or updated tiles (strict 56-byte EndureBuildingVertex v2 layout only).
        for (key, payload) in payloads {
            if let existing = buildingTilesGPU[key], existing.revision == payload.revision {
                continue
            }
            do {
                try EndureBuildingVertex.validateBuffers(vertices: payload.vertices,
                                                         opaqueIndices: payload.opaqueIndices,
                                                         contactIndices: payload.contactIndices)
            } catch let error as EndureBuildingBufferError {
                lastBuildingBufferError = error
                fputs("[ImmersiveMap][ERROR] Rejected GPU upload for procedural building tile '\(key)': \(error.localizedDescription)\n", stderr)
                buildingTilesGPU.removeValue(forKey: key)
                continue
            } catch {
                buildingTilesGPU.removeValue(forKey: key)
                continue
            }
            guard payload.vertices.isEmpty == false,
                  let vb = makeZUpSwizzledVertexBuffer(
                      data: payload.vertices,
                      stride: MemoryLayout<EndureBuildingVertex>.stride,
                      label: "EndureBldgV \(key)"
                  ) else {
                buildingTilesGPU.removeValue(forKey: key)
                continue
            }
            let opaqueIdx = payload.opaqueIndices.isEmpty ? nil : makeSharedBuffer(data: payload.opaqueIndices, label: "EndureBldgI \(key)")
            let opaqueCount = payload.opaqueIndices.count / MemoryLayout<UInt32>.stride
            let contactIdx = payload.contactIndices.isEmpty ? nil : makeSharedBuffer(data: payload.contactIndices, label: "EndureContactI \(key)")
            let contactCount = payload.contactIndices.count / MemoryLayout<UInt32>.stride
            let gpuBytes = vb.length + (opaqueIdx?.length ?? 0) + (contactIdx?.length ?? 0)
            buildingTilesGPU[key] = BuildingTileGPU(
                key: key,
                tile: payload.tile,
                tileLat: payload.tileLat,
                tileLng: payload.tileLng,
                vertexBuffer: vb,
                opaqueIndexBuffer: opaqueIdx,
                opaqueIndexCount: opaqueCount,
                contactIndexBuffer: contactIdx,
                contactIndexCount: contactCount,
                buildingAnchors: payload.buildingAnchors,
                revision: payload.revision,
                gpuBytes: gpuBytes
            )
        }
    }

    private func syncWaterTiles(_ payloads: [String: EndureWaterTilePayload]) {
        for key in Array(waterTilesGPU.keys) where payloads[key] == nil {
            waterTilesGPU.removeValue(forKey: key)
        }
        for (key, payload) in payloads {
            if let existing = waterTilesGPU[key], existing.revision == payload.revision {
                continue
            }
            guard payload.vertices.isEmpty == false,
                  payload.indices.isEmpty == false,
                  let vb = makeZUpSwizzledVertexBuffer(
                      data: payload.vertices,
                      stride: MemoryLayout<EndureWaterVertex>.stride,
                      label: "EndureWaterV \(key)"
                  ),
                  let ib = makeSharedBuffer(data: payload.indices, label: "EndureWaterI \(key)") else {
                waterTilesGPU.removeValue(forKey: key)
                continue
            }
            let count = payload.indices.count / MemoryLayout<UInt32>.stride
            let tile = EndureReliefResolver.tileForEndureKey(key, swLat: payload.originLat, swLng: payload.originLng)
            waterTilesGPU[key] = WaterTileGPU(
                key: key,
                tile: tile,
                originLat: payload.originLat,
                originLng: payload.originLng,
                isDynamic: payload.isDynamic,
                vertexBuffer: vb,
                indexBuffer: ib,
                indexCount: count,
                revision: payload.revision,
                gpuBytes: vb.length + ib.length
            )
        }
    }

    private func releaseSharedInstancedTexture(_ key: SharedInstancedTextureKey) {
        guard var entry = sharedInstancedTextures[key] else { return }
        entry.refCount -= 1
        if entry.refCount <= 0 {
            sharedInstancedTextures.removeValue(forKey: key)
        } else {
            sharedInstancedTextures[key] = entry
        }
    }

    private func syncInstancedAssets(_ payloads: [String: EndureInstancedAssetPayload]) {
        var didMutate = false
        for key in Array(instancedAssetsGPU.keys) where payloads[key] == nil {
            didMutate = true
            if let old = instancedAssetsGPU.removeValue(forKey: key), let texKey = old.sharedTextureKey {
                releaseSharedInstancedTexture(texKey)
            }
        }
        for (key, payload) in payloads {
            if let existing = instancedAssetsGPU[key], existing.revision == payload.revision {
                continue
            }
            didMutate = true
            if let old = instancedAssetsGPU.removeValue(forKey: key), let texKey = old.sharedTextureKey {
                releaseSharedInstancedTexture(texKey)
            }
            guard payload.vertices.isEmpty == false,
                  payload.indices.isEmpty == false,
                  let vb = makeZUpSwizzledVertexBuffer(
                      data: payload.vertices,
                      stride: MemoryLayout<EndureInstancedVertex>.stride,
                      label: "EndureAssetV \(key)"
                  ),
                  let ib = makeWindingSwappedIndexBuffer(data: payload.indices, label: "EndureAssetI \(key)") else {
                continue
            }
            let texture: MTLTexture?
            let sharedTexKey: SharedInstancedTextureKey?
            let texSortId: UInt32
            if let texData = payload.textureRGBA, let size = payload.textureSize, size.0 > 0, size.1 > 0 {
                let dedupKey = SharedInstancedTextureKey.compute(data: texData, width: size.0, height: size.1)
                if var existing = sharedInstancedTextures[dedupKey] {
                    existing.refCount += 1
                    sharedInstancedTextures[dedupKey] = existing
                    texture = existing.texture
                    sharedTexKey = dedupKey
                    texSortId = existing.id
                } else if let uploaded = EndureSharedResources.makeSRGBRGBA8Texture(
                    device: device,
                    data: texData,
                    width: size.0,
                    height: size.1,
                    label: "EndureAssetTex \(key)"
                ) {
                    let bytes = size.0 * size.1 * 4
                    let assignedId = nextSharedInstancedTextureId
                    nextSharedInstancedTextureId &+= 1
                    if nextSharedInstancedTextureId == 0 { nextSharedInstancedTextureId = 1 }
                    sharedInstancedTextures[dedupKey] = SharedInstancedTexture(
                        id: assignedId,
                        texture: uploaded,
                        byteSize: bytes,
                        refCount: 1
                    )
                    texture = uploaded
                    sharedTexKey = dedupKey
                    texSortId = assignedId
                } else {
                    texture = nil
                    sharedTexKey = nil
                    texSortId = 0
                }
            } else {
                texture = nil
                sharedTexKey = nil
                texSortId = 0
            }
            let meshId = nextInstancedAssetMeshId
            nextInstancedAssetMeshId &+= 1
            if nextInstancedAssetMeshId == 0 { nextInstancedAssetMeshId = 1 }
            instancedAssetsGPU[key] = InstancedAssetGPU(
                meshId: meshId,
                texSortId: texSortId,
                assetId: key,
                vertexBuffer: vb,
                indexBuffer: ib,
                indexCount: payload.indices.count / MemoryLayout<UInt32>.stride,
                texture: texture,
                sharedTextureKey: sharedTexKey,
                revision: payload.revision,
                bufferBytes: vb.length + ib.length
            )
        }
        if didMutate {
            instancedAssetRegistryVersion &+= 1
            if instancedAssetRegistryVersion == 0 { instancedAssetRegistryVersion = 1 }
        }
    }

    // MARK: - Binary `.immkit` Pack Loader & Direct Metal Module Registration

    /// Parses and retains a validated `.immkit` pack directly on the render subsystem,
    /// returning the number of modules in the pack.
    @discardableResult
    func loadKitPackImmKit(packName: String, data: Data) throws -> Int {
        let contents = try ImmKitContents.read(data)
        loadedImmKitPacks[packName] = LoadedImmKitPack(contents: contents, data: data)
        return contents.modules.count
    }

    /// Returns whether a `.immkit` pack is currently loaded under `packName`.
    func hasKitPackImmKit(packName: String) -> Bool {
        loadedImmKitPacks[packName] != nil
    }

    /// Creates one `MTLBuffer` directly from the raw `.immkit` byte ranges for `moduleId`
    /// with zero per-vertex CPU loop and registers it under `moduleKey`.
    @discardableResult
    func registerKitModuleFromImmKit(packName: String,
                                     moduleId: String,
                                     moduleKey: String,
                                     paletteId: String) -> Bool {
        guard let pack = loadedImmKitPacks[packName],
              let entry = pack.contents.module(id: moduleId),
              let packed = EndureKitModuleBufferLayout.makeBuffer(
                  device: device,
                  label: "EndureKitModule \(moduleKey)",
                  immKitData: pack.data,
                  entry: entry
              ) else {
            return false
        }
        kitModules[moduleKey] = KitModuleMesh(
            key: moduleKey,
            paletteId: paletteId,
            buffer: packed.buffer,
            vertexOffset: packed.layout.vertexOffset,
            stdIndexOffset: packed.layout.stdIndexOffset,
            stdIndexCount: packed.layout.stdIndexCount,
            nightIndexOffset: packed.layout.nightIndexOffset,
            nightIndexCount: packed.layout.nightIndexCount,
            byteSize: packed.buffer.length,
            lastUsedFrame: frameCounter,
            revision: 0
        )
        return true
    }

    /// Drops the retained `.immkit` binary for `packName` while leaving already-uploaded
    /// GPU `MTLBuffer` modules intact.
    func unloadKitPackImmKit(packName: String) {
        loadedImmKitPacks.removeValue(forKey: packName)
    }

    /// Decodes a single `.immkit` v2 module payload chunk (inflating RFC 1951 raw deflate if
    /// `codec == .deflateRaw`), validates exact byte length and indices `< vertexCount`,
    /// packs straight into ONE 256-byte-aligned `MTLBuffer` via `copyMemory`, and drops the
    /// temporary CPU `Data` immediately on return (zero retained CPU pack bytes).
    @discardableResult
    func registerKitModuleImmKitV2Chunk(moduleKey: String,
                                        paletteId: String,
                                        vertexCount: Int,
                                        stdIndexCount: Int,
                                        nightIndexCount: Int,
                                        codec: ImmKitV2Codec,
                                        chunkData: Data) throws -> Bool {
        let rawPayload = try decodeImmKitV2Chunk(
            vertexCount: vertexCount,
            stdIndexCount: stdIndexCount,
            nightIndexCount: nightIndexCount,
            codec: codec,
            chunkData: chunkData
        )
        guard let packed = EndureKitModuleBufferLayout.makeBuffer(
            device: device,
            label: "EndureKitModule \(moduleKey)",
            immKitV2RawPayload: rawPayload,
            vertexCount: vertexCount,
            stdIndexCount: stdIndexCount,
            nightIndexCount: nightIndexCount
        ) else {
            return false
        }
        kitModules[moduleKey] = KitModuleMesh(
            key: moduleKey,
            paletteId: paletteId,
            buffer: packed.buffer,
            vertexOffset: packed.layout.vertexOffset,
            stdIndexOffset: packed.layout.stdIndexOffset,
            stdIndexCount: packed.layout.stdIndexCount,
            nightIndexOffset: packed.layout.nightIndexOffset,
            nightIndexCount: packed.layout.nightIndexCount,
            byteSize: packed.buffer.length,
            lastUsedFrame: frameCounter,
            revision: 0
        )
        return true
    }

    // MARK: - Tree-Pattern Kit GPU Sync & Separate 48 MiB Refcounted LRU Budget

    /// Synchronizes shared kit palettes, single-buffer kit modules, and immutable per-tile
    /// instance buffers, then enforces `kitMeshBudgetBytes` (48 MiB default) by evicting only
    /// unreferenced, not-drawn-this-frame kit modules oldest-first (never touching procedural
    /// buildings or water tiles).
    func syncKitResources(snapshot: EndureWorldSnapshot) {
        lastSnapshotCpuPackBytes = snapshot.kitCpuPackBytes
        syncKitPalettes(snapshot.kitPalettes)
        syncKitModules(snapshot.kitModules)
        syncKitTiles(snapshot.kitTiles)

        for (moduleKey, refcount) in kitModuleRefcounts where refcount > 0 {
            kitModules[moduleKey]?.lastUsedFrame = frameCounter
        }

        let evicted = evictKitModulesIfOverBudget()
        if evicted.isEmpty == false {
            source.reportEvictedKitModuleKeys(evicted)
        }
    }

    private func syncKitPalettes(_ payloads: [String: EndureKitPalettePayload]) {
        for id in Array(kitPalettes.keys) where payloads[id] == nil {
            kitPalettes.removeValue(forKey: id)
        }
        for (id, payload) in payloads {
            if let existing = kitPalettes[id], existing.revision == payload.revision {
                continue
            }
            guard let tex = EndureSharedResources.makeSRGBRGBA8Texture(
                device: device,
                data: payload.rgba,
                width: payload.width,
                height: payload.height,
                label: "EndureKitPalette \(id)"
            ) else {
                kitPalettes.removeValue(forKey: id)
                continue
            }
            kitPalettes[id] = SharedKitPalette(
                id: id,
                texture: tex,
                byteSize: payload.width * payload.height * 4,
                revision: payload.revision
            )
        }
    }

    private func syncKitModules(_ payloads: [String: EndureKitModulePayload]) {
        for (key, existing) in kitModules where existing.revision != 0 && payloads[key] == nil {
            kitModules.removeValue(forKey: key)
        }
        var uploadedV2Modules: [(key: String, revision: UInt64)] = []
        for (key, payload) in payloads {
            if let existing = kitModules[key], existing.revision == payload.revision {
                continue
            }
            let packed: (buffer: MTLBuffer, layout: EndureKitModuleBufferLayout)?
            var isV2Raw = false
            switch payload.geometry {
            case let .typed(vertices, stdIndices, nightIndices):
                packed = EndureKitModuleBufferLayout.makeBuffer(
                    device: device,
                    label: "EndureKitModule \(key)",
                    vertices: vertices,
                    stdIndices: stdIndices,
                    nightIndices: nightIndices
                )
            case let .immKitPacked(data, layout):
                packed = EndureKitModuleBufferLayout.makeBuffer(
                    device: device,
                    label: "EndureKitModule \(key)",
                    packedData: data,
                    layout: layout
                )
            case let .immKitV2Raw(rawPayload, vertexCount, stdIndexCount, nightIndexCount):
                isV2Raw = true
                packed = EndureKitModuleBufferLayout.makeBuffer(
                    device: device,
                    label: "EndureKitModule \(key)",
                    immKitV2RawPayload: rawPayload,
                    vertexCount: vertexCount,
                    stdIndexCount: stdIndexCount,
                    nightIndexCount: nightIndexCount
                )
            case .gpuResident:
                // Already uploaded to GPU (CPU bytes were released); nothing to re-upload.
                continue
            }
            guard let packed else {
                kitModules.removeValue(forKey: key)
                continue
            }
            kitModules[key] = KitModuleMesh(
                key: key,
                paletteId: payload.paletteId,
                buffer: packed.buffer,
                vertexOffset: packed.layout.vertexOffset,
                stdIndexOffset: packed.layout.stdIndexOffset,
                stdIndexCount: packed.layout.stdIndexCount,
                nightIndexOffset: packed.layout.nightIndexOffset,
                nightIndexCount: packed.layout.nightIndexCount,
                byteSize: packed.buffer.length,
                lastUsedFrame: frameCounter,
                revision: payload.revision
            )
            if isV2Raw {
                uploadedV2Modules.append((key: key, revision: payload.revision))
            }
        }
        if uploadedV2Modules.isEmpty == false {
            source.reportUploadedKitModuleKeys(uploadedV2Modules)
        }
    }

    private func incrementKitTileRefcounts(for tile: KitTileInstances) {
        var seen: Set<String> = []
        for range in tile.ranges where range.instanceCount > 0 {
            if seen.insert(range.moduleKey).inserted {
                kitModuleRefcounts[range.moduleKey, default: 0] += 1
            }
        }
    }

    private func decrementKitTileRefcounts(for tile: KitTileInstances) {
        var seen: Set<String> = []
        for range in tile.ranges where range.instanceCount > 0 {
            if seen.insert(range.moduleKey).inserted {
                if let current = kitModuleRefcounts[range.moduleKey] {
                    if current <= 1 {
                        kitModuleRefcounts.removeValue(forKey: range.moduleKey)
                    } else {
                        kitModuleRefcounts[range.moduleKey] = current - 1
                    }
                }
            }
        }
    }

    private func syncKitTiles(_ payloads: [String: EndureKitTilePayload]) {
        for key in Array(kitTiles.keys) where payloads[key] == nil {
            if let removed = kitTiles.removeValue(forKey: key) {
                decrementKitTileRefcounts(for: removed)
            }
        }
        for (key, payload) in payloads {
            if let existing = kitTiles[key], existing.revision == payload.revision {
                continue
            }
            guard payload.instances.isEmpty == false,
                  payload.ranges.isEmpty == false else {
                if let removed = kitTiles.removeValue(forKey: key) {
                    decrementKitTileRefcounts(for: removed)
                }
                continue
            }
            let byteCount = payload.instances.count * MemoryLayout<EndureKitTileInstance>.stride
            guard let instBuf = payload.instances.withUnsafeBytes({ raw -> MTLBuffer? in
                guard let base = raw.baseAddress, byteCount > 0 else { return nil }
                let buf = device.makeBuffer(bytes: base, length: byteCount, options: .storageModeShared)
                buf?.label = "EndureKitTileInst \(key)"
                return buf
            }) else {
                if let removed = kitTiles.removeValue(forKey: key) {
                    decrementKitTileRefcounts(for: removed)
                }
                continue
            }
            var aabbMin = SIMD3<Float>(repeating: .infinity)
            var aabbMax = SIMD3<Float>(repeating: -.infinity)
            for inst in payload.instances {
                let tx = inst.row0.w
                let ty = inst.row1.w
                let tz = inst.row2.w
                if tx.isFinite && ty.isFinite && tz.isFinite {
                    let p = SIMD3<Float>(tx, ty, tz)
                    aabbMin = simd_min(aabbMin, p)
                    aabbMax = simd_max(aabbMax, p)
                }
            }
            if !aabbMin.x.isFinite {
                aabbMin = .zero
                aabbMax = .zero
            } else {
                let pad = SIMD3<Float>(repeating: Self.kitTileAABBPadMetres)
                aabbMin -= pad
                aabbMax += pad
            }
            let tileCoord = EndureReliefResolver.tileForEndureKey(key, swLat: payload.tileLat, swLng: payload.tileLng)
            let newTile = KitTileInstances(
                tileKey: key,
                tile: tileCoord,
                tileLat: payload.tileLat,
                tileLng: payload.tileLng,
                instanceBuffer: instBuf,
                instanceCount: payload.instances.count,
                ranges: payload.ranges,
                buildingPickSpans: payload.buildingPickSpans,
                aabbMinM: aabbMin,
                aabbMaxM: aabbMax,
                byteSize: instBuf.length,
                revision: payload.revision
            )
            if let oldTile = kitTiles[key] {
                decrementKitTileRefcounts(for: oldTile)
            }
            kitTiles[key] = newTile
            incrementKitTileRefcounts(for: newTile)
        }
    }

    private func evictKitModulesIfOverBudget() -> [(key: String, revision: UInt64)] {
        var totalModuleBytes = kitModules.values.reduce(0) { $0 + $1.byteSize }
        guard totalModuleBytes > kitMeshBudgetBytes else { return [] }

        let candidates = kitModules.values
            .filter { mod in
                kitModuleRefcounts[mod.key, default: 0] == 0
                    && kitModulesDrawnThisFrame.contains(mod.key) == false
            }
            .sorted {
                if $0.lastUsedFrame != $1.lastUsedFrame {
                    return $0.lastUsedFrame < $1.lastUsedFrame
                }
                return $0.key < $1.key
            }

        var evicted: [(key: String, revision: UInt64)] = []
        for mod in candidates {
            guard totalModuleBytes > kitMeshBudgetBytes else { break }
            if let removed = kitModules.removeValue(forKey: mod.key) {
                totalModuleBytes -= removed.byteSize
                kitModuleEvictionsTotal &+= 1
                evicted.append((key: removed.key, revision: removed.revision))
            }
        }
        return evicted
    }

    /// Evaluates zoom-based thinning, GPU displacement terrain lifts, and 600 m padded-AABB culling for all loaded kit tiles.
    func prepareKitTileDraws(planningZoom: Double,
                             cameraEye: SIMD3<Float>,
                             flatRenderPan: SIMD2<Double>,
                             renderMapSize: Double,
                             placements: [PlaceTile] = [],
                             relief: GroundReliefFrame? = nil) {
        preparedKitTileDraws.removeAll(keepingCapacity: true)
        preparedKitActiveTileKeys.removeAll(keepingCapacity: true)
        preparedKitLiftsByTile.removeAll(keepingCapacity: true)
        kitModulesDrawnThisFrame.removeAll(keepingCapacity: true)
        kitDrawnInstancesLastFrame = 0
        let kitShare = Self.kitDensityShare(zoom: planningZoom)
        guard kitShare > 0.0 else { return }

        for kitTile in kitTiles.values where kitTile.instanceCount > 0 && kitTile.ranges.isEmpty == false {
            let uniform = EndurePickMath.makeKitTileUniform(
                originLat: kitTile.tileLat,
                originLng: kitTile.tileLng,
                flatRenderPan: flatRenderPan,
                renderMapSize: renderMapSize
            )
            let kitGround: GroundRelief?
            if let relief, relief.isActive,
               let disp = EndureReliefResolver.displacement(for: kitTile.tile, placements: placements, relief: relief) {
                kitGround = relief.relief(for: kitTile.tile, terrain: disp)
            } else {
                kitGround = nil
            }
            let reliefUniforms = EndureReliefResolver.surfaceReliefUniforms(
                for: kitTile.tile,
                ground: kitGround,
                frame: relief
            )
            let liftZWorld: Double
            if let relief, relief.isActive, let kitGround, relief.strength > 0.0001, relief.worldUnitsPerMetre > 0 {
                let centerM = kitGround.metres(atTileUV: SIMD2<Float>(0.5, 0.5))
                liftZWorld = Double((centerM - relief.datumMetres) * relief.strength * relief.worldUnitsPerMetre)
            } else {
                liftZWorld = 0
            }

            let origin = SIMD3<Double>(Double(uniform.originAndScale.x),
                                       Double(uniform.originAndScale.y),
                                       Double(uniform.originAndScale.z) + liftZWorld)
            let tileU = Double(uniform.originAndScale.w)
            let safeUpm = max(tileU, 1e-9)
            let minW = SIMD3<Double>(
                origin.x + Double(kitTile.aabbMinM.x) * tileU,
                origin.y + Double(kitTile.aabbMinM.y) * tileU,
                origin.z + Double(kitTile.aabbMinM.z) * tileU
            )
            let maxW = SIMD3<Double>(
                origin.x + Double(kitTile.aabbMaxM.x) * tileU,
                origin.y + Double(kitTile.aabbMaxM.y) * tileU,
                origin.z + Double(kitTile.aabbMaxM.z) * tileU
            )
            let lo = simd_min(minW, maxW)
            let hi = simd_max(minW, maxW)
            let dx = (Double(cameraEye.x) - min(max(Double(cameraEye.x), lo.x), hi.x)) / safeUpm
            let dy = (Double(cameraEye.y) - min(max(Double(cameraEye.y), lo.y), hi.y)) / safeUpm
            let dz = (Double(cameraEye.z) - min(max(Double(cameraEye.z), lo.z), hi.z)) / safeUpm
            let aabbDistM = Float((dx * dx + dy * dy + dz * dz).squareRoot())
            if aabbDistM > Self.kitMaxDrawDistanceMetres {
                continue
            }

            var thinnedRanges: [(rangeIndex: Int, drawnCount: Int)] = []
            thinnedRanges.reserveCapacity(kitTile.ranges.count)
            var tileDrawn = 0
            for (rangeIdx, range) in kitTile.ranges.enumerated() {
                let drawn = Self.kitThinnedCount(instanceCount: range.instanceCount, share: kitShare)
                if drawn > 0 {
                    thinnedRanges.append((rangeIndex: rangeIdx, drawnCount: drawn))
                    tileDrawn += drawn
                    kitModulesDrawnThisFrame.insert(range.moduleKey)
                    kitModules[range.moduleKey]?.lastUsedFrame = frameCounter
                }
            }
            if thinnedRanges.isEmpty == false {
                preparedKitTileDraws.append(PreparedKitTileDraw(
                    tile: kitTile,
                    uniform: uniform,
                    reliefUniforms: reliefUniforms,
                    reliefTexture: kitGround?.texture ?? resources.fallbackReliefTexture,
                    thinnedRanges: thinnedRanges
                ))
                preparedKitActiveTileKeys.insert(kitTile.tileKey)
                if let relief, relief.isActive, let kitGround,
                   relief.strength > 0.0001, relief.worldUnitsPerMetre > 0,
                   kitTile.buildingPickSpans.isEmpty == false {
                    let tileSizeM = max(EndureReliefResolver.tileSizeMeters(for: kitTile.tile), 1.0)
                    let invTileSize = 1.0 / tileSizeM
                    var spanLifts: [Float] = []
                    spanLifts.reserveCapacity(kitTile.buildingPickSpans.count)
                    for span in kitTile.buildingPickSpans {
                        let u = min(max(span.centroidMeters.x * invTileSize, 0.0), 1.0)
                        let v = min(max(1.0 - span.centroidMeters.y * invTileSize, 0.0), 1.0)
                        spanLifts.append(kitGround.metres(atTileUV: SIMD2<Float>(u, v)))
                    }
                    preparedKitLiftsByTile[kitTile.tileKey] = spanLifts
                }
                kitDrawnInstancesLastFrame += tileDrawn
            }
        }
    }

    /// Test-only helper exercising full snapshot sync, LRU eviction, and GPU stats reporting
    /// without requiring a full `FrameContext` render graph.
    func syncSnapshotForTesting(_ snapshot: EndureWorldSnapshot) -> EndureGpuStats {
        frameCounter &+= 1
        syncTextures(snapshot.textures)
        syncBuildingTiles(snapshot.buildingTiles)
        syncWaterTiles(snapshot.waterTiles)
        syncInstancedAssets(snapshot.instancedAssets)
        syncKitResources(snapshot: snapshot)
        let stats = computeGpuStats()
        source.reportGpuStats(stats)
        return stats
    }

    private func rebuildRoutes(_ routes: [EndureDrapedRoute],
                               revision: UInt64,
                               elevationSampler: (Double, Double) -> Double?) {
        routeMeshesRevision = revision
        routeMeshesGPU = buildRouteGPUBuffers(routes, elevationSampler: elevationSampler)
    }

    private func rebuildMvtRoutes(_ routes: [EndureDrapedRoute],
                                  elevationSampler: (Double, Double) -> Double?) {
        mvtRouteMeshesGPU = buildRouteGPUBuffers(routes, elevationSampler: elevationSampler)
    }

    private func buildRouteGPUBuffers(_ routes: [EndureDrapedRoute],
                                      elevationSampler: (Double, Double) -> Double?) -> [RouteGPU] {
        var result: [RouteGPU] = []
        result.reserveCapacity(routes.count)
        for route in routes {
            guard let built = EndureGeometryBuilders.buildDrapedRouteMesh(route: route, elevationSampler: elevationSampler),
                  let vb = device.makeBuffer(bytes: built.vertices,
                                             length: built.vertices.count * MemoryLayout<EndureRouteVertex>.stride,
                                             options: .storageModeShared),
                  let ib = device.makeBuffer(bytes: built.indices,
                                             length: built.indices.count * MemoryLayout<UInt32>.stride,
                                             options: .storageModeShared) else {
                continue
            }
            result.append(RouteGPU(
                originLat: built.originLat,
                originLng: built.originLng,
                vertexBuffer: vb,
                indexBuffer: ib,
                indexCount: built.indices.count,
                route: built.route,
                gpuBytes: vb.length + ib.length
            ))
        }
        return result
    }

    private func rebuildVolumes(_ volumes: [EndureOverlayVolume],
                                revision: UInt64,
                                elevationSampler: (Double, Double) -> Double?) {
        volumeMeshRevision = revision
        volumeMeshGPU = nil
        guard let built = EndureGeometryBuilders.buildOverlayVolumesMesh(volumes: volumes, elevationSampler: elevationSampler),
              let vb = device.makeBuffer(bytes: built.vertices,
                                         length: built.vertices.count * MemoryLayout<EndureVolumeVertex>.stride,
                                         options: .storageModeShared),
              let ib = device.makeBuffer(bytes: built.indices,
                                         length: built.indices.count * MemoryLayout<UInt32>.stride,
                                         options: .storageModeShared) else {
            return
        }
        volumeMeshGPU = VolumeGPU(
            originLat: built.originLat,
            originLng: built.originLng,
            vertexBuffer: vb,
            indexBuffer: ib,
            indexCount: built.indices.count,
            gpuBytes: vb.length + ib.length
        )
    }

    /// Copies packed vertex data (`pos: float3` at offset 0, `normal: float3` at offset 12)
    /// into a shared `MTLBuffer`, swizzling Y-up `(+X east, +Y up, +Z north)` into
    /// Core WGSL Z-up `(+X east, +Y north, +Z up)` by swapping `pos.(y, z)` and `normal.(y, z)`.
    private func makeZUpSwizzledVertexBuffer(data: Data, stride: Int, label: String) -> MTLBuffer? {
        guard data.isEmpty == false, stride >= 24, data.count % stride == 0,
              let buf = device.makeBuffer(length: data.count, options: .storageModeShared) else {
            return nil
        }
        buf.label = label
        let dst = buf.contents()
        data.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            dst.copyMemory(from: src, byteCount: data.count)
        }
        let vertexCount = data.count / stride
        for i in 0..<vertexCount {
            let base = i * stride
            let py = dst.loadUnaligned(fromByteOffset: base + 4, as: Float.self)
            let pz = dst.loadUnaligned(fromByteOffset: base + 8, as: Float.self)
            dst.storeBytes(of: pz, toByteOffset: base + 4, as: Float.self)
            dst.storeBytes(of: py, toByteOffset: base + 8, as: Float.self)

            let ny = dst.loadUnaligned(fromByteOffset: base + 16, as: Float.self)
            let nz = dst.loadUnaligned(fromByteOffset: base + 20, as: Float.self)
            dst.storeBytes(of: nz, toByteOffset: base + 16, as: Float.self)
            dst.storeBytes(of: ny, toByteOffset: base + 20, as: Float.self)
        }
        return buf
    }

    /// Copies `UInt32` triangle indices into a shared `MTLBuffer`, swapping `(i1, i2)` in
    /// every triangle so RH CCW Z-up front-facing winding is preserved after swapping Y and Z.
    private func makeWindingSwappedIndexBuffer(data: Data, label: String) -> MTLBuffer? {
        guard data.isEmpty == false, data.count % MemoryLayout<UInt32>.stride == 0,
              let buf = device.makeBuffer(length: data.count, options: .storageModeShared) else {
            return nil
        }
        buf.label = label
        let dst = buf.contents()
        data.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            dst.copyMemory(from: src, byteCount: data.count)
        }
        let count = data.count / MemoryLayout<UInt32>.stride
        let ptr = dst.bindMemory(to: UInt32.self, capacity: count)
        var i = 0
        while i + 2 < count {
            let tmp = ptr[i + 1]
            ptr[i + 1] = ptr[i + 2]
            ptr[i + 2] = tmp
            i += 3
        }
        return buf
    }

    private func makeSharedBuffer(data: Data, label: String) -> MTLBuffer? {
        guard data.isEmpty == false else { return nil }
        return data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            let buf = device.makeBuffer(bytes: base, length: data.count, options: .storageModeShared)
            buf?.label = label
            return buf
        }
    }

    func computeGpuStats() -> EndureGpuStats {
        var bufferCount = buildingReliefLifts.cachedBufferCount
        var bufferBytes = buildingReliefLifts.cachedGpuBytes
        var textureCount = (paletteTexture != nil ? 1 : 0) + (facadeAtlasTexture != nil ? 1 : 0)
        var textureBytes = texturesGpuBytes

        // D-28: Keep `buildingAndWaterGpuBytes` strictly scoped to buildings + relief lifts + water
        // (splitting instanced props, draped routes, and overlay volumes into `propsAndOverlaysGpuBytes`).
        var buildingAndWater = texturesGpuBytes + buildingReliefLifts.cachedGpuBytes
        for t in buildingTilesGPU.values {
            buildingAndWater += t.gpuBytes
            bufferCount += 1 + (t.opaqueIndexBuffer != nil ? 1 : 0) + (t.contactIndexBuffer != nil ? 1 : 0)
            bufferBytes += t.gpuBytes
        }
        for w in waterTilesGPU.values {
            buildingAndWater += w.gpuBytes
            bufferCount += 2
            bufferBytes += w.gpuBytes
        }

        var propsAndOverlays = 0
        for a in instancedAssetsGPU.values {
            propsAndOverlays += a.gpuBytes
            bufferCount += 2
            bufferBytes += a.bufferBytes
        }
        for sharedTex in sharedInstancedTextures.values {
            propsAndOverlays += sharedTex.byteSize
            textureCount += 1
            textureBytes += sharedTex.byteSize
        }
        for pool in instancedBatchPools.values {
            let poolBytes = pool.totalBytes
            propsAndOverlays += poolBytes
            bufferCount += pool.bufferCount
            bufferBytes += poolBytes
        }
        if let camBuf = tilePropCameraBuffer {
            propsAndOverlays += camBuf.length
            bufferCount += 1
            bufferBytes += camBuf.length
        }
        for r in routeMeshesGPU {
            propsAndOverlays += r.gpuBytes
            bufferCount += 2
            bufferBytes += r.gpuBytes
        }
        for r in mvtRouteMeshesGPU {
            propsAndOverlays += r.gpuBytes
            bufferCount += 2
            bufferBytes += r.gpuBytes
        }
        if let v = volumeMeshGPU {
            propsAndOverlays += v.gpuBytes
            bufferCount += 2
            bufferBytes += v.gpuBytes
        }

        var kitPaletteBytes = 0
        for p in kitPalettes.values {
            kitPaletteBytes += p.byteSize
            textureCount += 1
            textureBytes += p.byteSize
        }

        var kitModuleBytes = 0
        for m in kitModules.values {
            kitModuleBytes += m.byteSize
            bufferCount += 1
            bufferBytes += m.byteSize
        }

        var kitInstanceCount = 0
        var kitTileInstanceBytes = 0
        for t in kitTiles.values {
            kitInstanceCount += t.instanceCount
            kitTileInstanceBytes += t.byteSize
            bufferCount += 1
            bufferBytes += t.byteSize
        }

        let tileCount = buildingTilesGPU.count + waterTilesGPU.count + kitTiles.count
        let subsystemPackBytes = loadedImmKitPacks.values.reduce(UInt64(0)) { $0 &+ UInt64($1.data.count) }
        let kitCpuPackBytes = lastSnapshotCpuPackBytes &+ subsystemPackBytes

        return EndureGpuStats(
            buildingAndWaterGpuBytes: buildingAndWater,
            propsAndOverlaysGpuBytes: propsAndOverlays,
            kitPaletteCount: kitPalettes.count,
            kitPaletteBytes: kitPaletteBytes,
            kitModuleCount: kitModules.count,
            kitModuleBytes: kitModuleBytes,
            kitTileCount: kitTiles.count,
            kitInstanceCount: kitInstanceCount,
            kitDrawnInstancesLastFrame: kitDrawnInstancesLastFrame,
            kitTileInstanceBytes: kitTileInstanceBytes,
            kitModuleEvictionsTotal: kitModuleEvictionsTotal,
            kitCpuPackBytes: kitCpuPackBytes,
            bufferCount: bufferCount,
            bufferBytes: bufferBytes,
            textureCount: textureCount,
            textureBytes: textureBytes,
            tileCount: tileCount
        )
    }

    /// Releases every cached Metal buffer, texture, kit pack, and per-frame draw
    /// reference owned by this subsystem and reports zeroed stats back to the source.
    func releaseAllGPUResources() {
        let hadAnyResources = paletteTexture != nil
            || facadeAtlasTexture != nil
            || texturesGpuBytes != 0
            || buildingTilesGPU.isEmpty == false
            || waterTilesGPU.isEmpty == false
            || instancedAssetsGPU.isEmpty == false
            || instancedBatchPools.isEmpty == false
            || tilePropCameraBuffer != nil
            || kitPalettes.isEmpty == false
            || kitModules.isEmpty == false
            || kitTiles.isEmpty == false
            || loadedImmKitPacks.isEmpty == false
            || routeMeshesGPU.isEmpty == false
            || mvtRouteMeshesGPU.isEmpty == false
            || volumeMeshGPU != nil
            || buildingReliefLifts.cachedBufferCount > 0

        paletteTexture = nil
        facadeAtlasTexture = nil
        texturesRevision = 0
        texturesGpuBytes = 0

        buildingTilesGPU.removeAll()
        waterTilesGPU.removeAll()
        instancedAssetsGPU.removeAll()
        instancedAssetRegistryVersion &+= 1
        if instancedAssetRegistryVersion == 0 { instancedAssetRegistryVersion = 1 }
        sharedInstancedTextures.removeAll()
        instancedBatchPools.removeAll()
        buildingTileParsedKeys.removeAll()
        buildingsSignatureByTileScratch.removeAll()
        tilePropTotalsScratch.removeAll()
        tilePropCameraBuffer = nil
        tilePropCameraBufferCapacityPerRing = 0
        currentTilePropCameraRingSlot = 0
        instancedRecordsScratch.removeAll()

        kitPalettes.removeAll()
        kitModules.removeAll()
        kitTiles.removeAll()
        kitModuleRefcounts.removeAll()
        kitModulesDrawnThisFrame.removeAll()
        loadedImmKitPacks.removeAll()
        lastSnapshotCpuPackBytes = 0

        routeMeshesGPU.removeAll()
        routeMeshesRevision = 0
        mvtRouteMeshesGPU.removeAll()
        mvtRouteSignature = (0, 0, -1, 0)
        volumeMeshGPU = nil
        volumeMeshRevision = 0
        cachedReliefSignature = nil
        buildingReliefLifts.removeAll()
        propGroundCache.removeAll()

        currentSnapshot = nil
        preparedBuildingDraws.removeAll()
        preparedTilePropCameras.removeAll()
        preparedTilePropCameraIndexByKey.removeAll()
        tilePropCameraIdByKey.removeAll()
        preparedInstancedDraws.removeAll()
        preparedInstancedShadowDraws.removeAll()
        preparedKitTileDraws.removeAll()
        preparedKitActiveTileKeys.removeAll()
        preparedKitLiftsByTile.removeAll()
        kitDrawnInstancesLastFrame = 0
        preparedWaterDraws.removeAll()
        preparedRouteDraws.removeAll()
        preparedMvtRouteDraws.removeAll()
        preparedVolumeDraw = nil
        preparedUserLocationDraws.removeAll()
        preparedWeatherCamera = nil
        preparedLightningBuffer = nil
        preparedLightningVertexCount = 0
        lastPreparedPickState = nil
        lastSeenArchiveFootprints = .empty
        lastSeenDrawnArchiveTiles = []
        needsSceneModelsLayer = false
        needsAppLayersLayer = false

        if hadAnyResources {
            source.reportGpuStats(computeGpuStats())
        }
    }

    func teardown() {
        releaseAllGPUResources()
    }

    deinit {
        releaseAllGPUResources()
    }

    func handleMemoryWarning() {
        // Drop non-essential cached route/volume meshes; controller will rebuild on next frame.
        routeMeshesGPU.removeAll()
        routeMeshesRevision = 0
        mvtRouteMeshesGPU.removeAll()
        mvtRouteSignature = (0, 0, -1, 0)
        volumeMeshGPU = nil
        volumeMeshRevision = 0
        buildingReliefLifts.removeAll()
        propGroundCache.removeAll()

        // Evict any unreferenced, not-drawn-this-frame kit modules to reclaim memory without
        // touching active tiles.
        var evicted: [(key: String, revision: UInt64)] = []
        for key in Array(kitModules.keys)
        where kitModuleRefcounts[key, default: 0] == 0
            && kitModulesDrawnThisFrame.contains(key) == false {
            if let removed = kitModules.removeValue(forKey: key) {
                kitModuleEvictionsTotal &+= 1
                evicted.append((key: removed.key, revision: removed.revision))
            }
        }
        if evicted.isEmpty == false {
            source.reportEvictedKitModuleKeys(evicted)
        }
    }
}
