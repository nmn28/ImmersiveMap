// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Foundation
import Metal
import simd

// MARK: - GPU Uniform Mirrors (16-byte aligned, matched in EndureUniforms.h)

/// Swift mirror of `EndureEnvironmentUniforms` in `EndureUniforms.h` (160 bytes).
public struct EndureEnvironmentUniforms: Equatable, Sendable {
    public var sunDirAndNight: SIMD4<Float>
    public var sunColorAndDusk: SIMD4<Float>
    public var ambientColorAndHour: SIMD4<Float>
    public var fogColorAndNear: SIMD4<Float>
    public var fogParams: SIMD4<Float>
    public var fxParams: SIMD4<Float>
    public var avatarCutout: SIMD4<Float>
    public var waterParams0: SIMD4<Float>
    public var waterParams1: SIMD4<Float>
    public var windVecAndPad: SIMD4<Float>

    public init(sunDirAndNight: SIMD4<Float> = SIMD4<Float>(0.45, 0.43, 0.78, 0.0),
                sunColorAndDusk: SIMD4<Float> = SIMD4<Float>(1.0, 0.96, 0.88, 0.0),
                ambientColorAndHour: SIMD4<Float> = SIMD4<Float>(0.42, 0.48, 0.56, 13.0),
                fogColorAndNear: SIMD4<Float> = SIMD4<Float>(0.76, 0.85, 0.94, 450.0),
                fogParams: SIMD4<Float> = SIMD4<Float>(2400.0, 0.0, 0.0, 0.0),
                fxParams: SIMD4<Float> = SIMD4<Float>(0.45, 0.35, 0.0, -1.0),
                avatarCutout: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 1.0, 0.0),
                waterParams0: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 0.0, 0.0),
                waterParams1: SIMD4<Float> = SIMD4<Float>(3.0, 0.4, 0.0, 0.0),
                windVecAndPad: SIMD4<Float> = SIMD4<Float>(2.1213, -2.1213, 1.0, 0.0)) {
        self.sunDirAndNight = sunDirAndNight
        self.sunColorAndDusk = sunColorAndDusk
        self.ambientColorAndHour = ambientColorAndHour
        self.fogColorAndNear = fogColorAndNear
        self.fogParams = fogParams
        self.fxParams = fxParams
        self.avatarCutout = avatarCutout
        self.waterParams0 = waterParams0
        self.waterParams1 = waterParams1
        self.windVecAndPad = windVecAndPad
    }
}

/// Legacy per-draw transform helper struct retained for pick/grounding tests (160 bytes).
struct EndureTileTransformUniforms {
    var mvp: simd_float4x4
    var modelToWorld: simd_float4x4
    var cameraLocalPos: SIMD4<Float>
    var tileWorldOffset: SIMD4<Float>
}

/// Swift mirror of `EndureBuildingCamera` in generated `endure_buildings*.metal` (160 bytes, 16-byte aligned).
struct EndureBuildingCamera {
    var projectionView: simd_float4x4
    var cameraPos: SIMD4<Float>
    var lightProjectionView: simd_float4x4
    /// `x = clipPlaneZ` (render world units), `y = 1` when clipping below `x`, `zw = pad`.
    var clipPlane: SIMD4<Float>

    init(projectionView: simd_float4x4,
         cameraPos: SIMD4<Float>,
         lightProjectionView: simd_float4x4 = matrix_identity_float4x4,
         clipPlane: SIMD4<Float> = .zero) {
        self.projectionView = projectionView
        self.cameraPos = cameraPos
        self.lightProjectionView = lightProjectionView
        self.clipPlane = clipPlane
    }
}

/// Swift mirror of `EndureKitCamera` in generated `endure_kits.metal` and `endure_kit_tiles*.metal` (160 bytes, 16-byte aligned).
struct EndureKitCamera {
    var projectionView: simd_float4x4
    var cameraPos: SIMD4<Float>
    var lightProjectionView: simd_float4x4
    /// Maps `in.worldPos * w + xyz` to render world space for `sampleShadowFactor` (`(0,0,0,1)` when already in world space).
    var shadowWorldOriginScale: SIMD4<Float>

    init(projectionView: simd_float4x4,
         cameraPos: SIMD4<Float>,
         lightProjectionView: simd_float4x4 = matrix_identity_float4x4,
         shadowWorldOriginScale: SIMD4<Float> = SIMD4<Float>(0, 0, 0, 1)) {
        self.projectionView = projectionView
        self.cameraPos = cameraPos
        self.lightProjectionView = lightProjectionView
        self.shadowWorldOriginScale = shadowWorldOriginScale
    }
}

/// Byte-for-byte mirror of Naga's generated `ShadowCascade` (112 bytes) in `endure_*.metal`.
struct EndureShadowCascadeUniform {
    var worldToShadowTexture: simd_float4x4
    var tentSpread: Float
    var fadeStartDistance: Float
    var depthBias: Float
    var fadeEndDistance: Float
    var uvMinimum: SIMD2<Float>
    var uvMaximum: SIMD2<Float>
    var normalOffsetWorld: Float
    var _padding0: Float = 0
    var texelSizeUV: SIMD2<Float>

    init(from c: ShadowCascadeUniform) {
        self.worldToShadowTexture = c.worldToShadowTexture
        self.tentSpread = c.tentSpread
        self.fadeStartDistance = c.fadeStartDistance
        self.depthBias = c.depthBias
        self.fadeEndDistance = c.fadeEndDistance
        self.uvMinimum = c.uvMinimum
        self.uvMaximum = c.uvMaximum
        self.normalOffsetWorld = c.normalOffsetWorld
        self.texelSizeUV = c.texelSizeUV
    }
}

/// Byte-for-byte mirror of Naga's generated `Shadow` (320 bytes, matching `shadow.wgsl`)
/// where `eyeAndStrength` packs `strength` in `.w` (offset +12) unlike Swift's `ShadowUniform` (offset +16).
struct EndureShadowUniform {
    var near: EndureShadowCascadeUniform
    var far: EndureShadowCascadeUniform
    var eyeAndStrength: SIMD4<Float>
    var lightDirectionAndPad: SIMD4<Float>
    var tintAndPad: SIMD4<Float>
    var fadeCenterAndPad: SIMD4<Float>

    init(from s: ShadowUniform) {
        self.near = EndureShadowCascadeUniform(from: s.near)
        self.far = EndureShadowCascadeUniform(from: s.far)
        self.eyeAndStrength = SIMD4<Float>(s.eye.x, s.eye.y, s.eye.z, s.strength)
        self.lightDirectionAndPad = SIMD4<Float>(s.lightDirection.x, s.lightDirection.y, s.lightDirection.z, 0)
        self.tintAndPad = SIMD4<Float>(s.tint.x, s.tint.y, s.tint.z, 0)
        self.fadeCenterAndPad = SIMD4<Float>(s.fadeCenter.x, s.fadeCenter.y, 0, 0)
    }

    static let disabled = EndureShadowUniform(from: .disabled)
}

/// Swift mirror of `EndurePostUniform` in generated `endure_post.metal` (48 bytes).
struct EndurePostUniform {
    var texelAndDir: SIMD4<Float>
    var params: SIMD4<Float>
    var projParams: SIMD4<Float>
}

/// Swift mirror of `EndureLightCamera` in generated `endure_lights.metal` (144 bytes).
struct EndureLightCamera {
    var projectionView: simd_float4x4
    var eyeAndMetersPerUnit: SIMD4<Float>
    var camRightAndFovX: SIMD4<Float>
    var camUpAndFovY: SIMD4<Float>
    var camForwardAndNear: SIMD4<Float>
    var farViewportAndNight: SIMD4<Float>
}

/// Swift mirror of `LightInstanceIn` in generated `endure_lights.metal` (32 bytes).
struct EndureLightInstance {
    var originAndRadius: SIMD4<Float>
    var colorAndIntensity: SIMD4<Float>
}

/// Swift mirror of `EndureBuildingTile` / `EndureKitTile` (80 bytes, 16-byte aligned).
struct EndureBuildingTile {
    var model: simd_float4x4
    var originAndScale: SIMD4<Float>
}

typealias EndureKitTileUniform = EndureBuildingTile

/// Swift mirror of `EndureWaterCamera` in `endure_water.metal` (96 bytes, 16-byte aligned).
struct EndureWaterCamera {
    var projectionView: simd_float4x4
    var cameraPos: SIMD4<Float>
    /// `(reflectionStrength, planeZWorld, 1/widthPx, 1/heightPx)`.
    var reflectionParams: SIMD4<Float>

    init(projectionView: simd_float4x4,
         cameraPos: SIMD4<Float>,
         reflectionParams: SIMD4<Float> = .zero) {
        self.projectionView = projectionView
        self.cameraPos = cameraPos
        self.reflectionParams = reflectionParams
    }
}

/// Swift mirror of `EndureWaterTile` in `endure_water.metal` (80 bytes, 16-byte aligned).
struct EndureWaterTile {
    var model: simd_float4x4
    /// `xy = tile world origin in metres`, `z = tileU (worldUnitsPerMeter)`, `w = pad`.
    var originMetres: SIMD4<Float>
}

/// Swift mirror of `EndureOverlayCamera` in `endure_overlays.metal` (96 bytes, 16-byte aligned).
struct EndureOverlayCamera {
    var projectionView: simd_float4x4
    var cameraPos: SIMD4<Float>
    /// `(activeProgress, widthMeters, glowBoost, globalOpacity)` for routes; unused for volumes.
    var overlayParams: SIMD4<Float>
}

/// Swift mirror of `EndureWeatherCamera` in `endure_weather.metal` (128 bytes, 16-byte aligned).
struct EndureWeatherCamera {
    var projectionView: simd_float4x4
    /// `xyz = flat world eye`, `w = metersPerUnit`.
    var cameraPos: SIMD4<Float>
    /// `xyz = flat world camera right`, `w = unitsPerMeter`.
    var cameraRight: SIMD4<Float>
    /// `xyz = flat world camera up`, `w = 0`.
    var cameraUp: SIMD4<Float>
    /// `(species [0..3], intensity, domeRadiusM, lightningFlash)`.
    var weatherParams: SIMD4<Float>
}

/// Swift mirror of `EndureUserLocationUniforms` in `EndureUserLocation.metal` (112 bytes).
struct EndureUserLocationUniforms {
    var mvp: simd_float4x4
    var centerAndHalfExtent: SIMD4<Float>
    var radiiAndHeading: SIMD4<Float>
    var colorAndMode: SIMD4<Float>
}

/// Swift mirror of `EndureReliefLiftUniform` in `endure_buildings.metal` (32 bytes, 16-byte aligned).
/// Field order: `frame` FIRST (offset 0), `displacementSubrect` SECOND (offset 16).
struct EndureBuildingReliefUniforms: Equatable, Sendable {
    /// `(worldUnitsPerMetre, datumMetres, strength, liftCount)`.
    var frame: SIMD4<Float>
    /// `(originX, originY, scale, tileSizeM)` inside the bound `R16Float` displacement texture.
    var displacementSubrect: SIMD4<Float>

    var subrect: SIMD4<Float> {
        get { displacementSubrect }
        set { displacementSubrect = newValue }
    }

    init(frame: SIMD4<Float>, displacementSubrect: SIMD4<Float>) {
        self.frame = frame
        self.displacementSubrect = displacementSubrect
    }

    init(frame: SIMD4<Float>, subrect: SIMD4<Float>) {
        self.frame = frame
        self.displacementSubrect = subrect
    }

    static let disabled = EndureBuildingReliefUniforms(
        frame: SIMD4<Float>(0, 0, 0, 0),
        displacementSubrect: SIMD4<Float>(0, 0, 1, 1)
    )
}

/// Swift mirror of `EndureKitReliefUniform` / `EndureWaterReliefUniform` in
/// `endure_kit_tiles.metal` and `endure_water.metal` (32 bytes, 16-byte aligned).
/// Field order: `subrect` FIRST (offset 0), `frame` SECOND (offset 16).
struct EndureSurfaceReliefUniforms: Equatable, Sendable {
    /// `(originX, originY, scale, tileSizeM)` inside the bound `R16Float` displacement texture.
    var subrect: SIMD4<Float>
    /// `(worldUnitsPerMetre, datumMetres, strength, aux)`.
    var frame: SIMD4<Float>

    init(subrect: SIMD4<Float>, frame: SIMD4<Float>) {
        self.subrect = subrect
        self.frame = frame
    }

    static let disabled = EndureSurfaceReliefUniforms(
        subrect: SIMD4<Float>(0, 0, 1, 1),
        frame: SIMD4<Float>(0, 0, 0, 0)
    )
}

typealias EndureReliefLiftUniforms = EndureBuildingReliefUniforms
typealias EndureKitReliefUniforms = EndureSurfaceReliefUniforms
typealias EndureWaterReliefUniforms = EndureSurfaceReliefUniforms

// MARK: - Packed GPU Vertex & Instance Structs (matched in EndureUniforms.h)

/// Swift mirror of `EndureBuildingVertex` in `EndureUniforms.h` (56 bytes, 14 floats).
public struct EndureBuildingVertex: Equatable, Sendable {
    public var px: Float
    public var py: Float
    public var pz: Float
    public var nx: Float
    public var ny: Float
    public var nz: Float
    public var u: Float
    public var v: Float
    public var wallU: Float
    public var wallV: Float
    public var seed: Float
    public var facadeType: Float
    public var floorH: Float
    public var flags: Float

    public init(pos: SIMD3<Float>,
                normal: SIMD3<Float>,
                uv: SIMD2<Float>,
                wallUv: SIMD2<Float>,
                seedFacade: SIMD4<Float>) {
        self.px = pos.x
        self.py = pos.y
        self.pz = pos.z
        self.nx = normal.x
        self.ny = normal.y
        self.nz = normal.z
        self.u = uv.x
        self.v = uv.y
        self.wallU = wallUv.x
        self.wallV = wallUv.y
        self.seed = seedFacade.x
        self.facadeType = seedFacade.y
        self.floorH = seedFacade.z
        self.flags = seedFacade.w
    }

    public var position: SIMD3<Float> { SIMD3<Float>(px, py, pz) }

    /// Strict 56-byte v2 vertex stride (`14 * Float`, including `wallUv`).
    public static let v2StrideBytes = MemoryLayout<EndureBuildingVertex>.stride
    /// Removed legacy v1 vertex stride (`12 * Float`, missing `wallUv`).
    public static let legacyV1StrideBytes = 48

    /// Validates that procedural building vertex and index buffers strictly match
    /// the 56-byte `EndureBuildingVertex` (v2) layout. Rejects legacy 48-byte v1
    /// or otherwise wrong-stride buffers loudly — never adapts or fabricates `wallUv`.
    public static func validateBuffers(vertices: Data,
                                       opaqueIndices: Data = Data(),
                                       contactIndices: Data = Data()) throws {
        let stride = v2StrideBytes
        guard vertices.count % stride == 0 else {
            let looksLikeV1 = vertices.count > 0 && vertices.count % legacyV1StrideBytes == 0
            throw EndureBuildingBufferError.invalidVertexStride(
                byteCount: vertices.count,
                expectedStride: stride,
                looksLikeLegacyV1: looksLikeV1
            )
        }
        let vertexCount = vertices.count / stride
        try validateIndexBuffer(opaqueIndices, kind: "opaque", vertexCount: vertexCount)
        try validateIndexBuffer(contactIndices, kind: "contact", vertexCount: vertexCount)
    }

    private static func validateIndexBuffer(_ data: Data, kind: String, vertexCount: Int) throws {
        let indexStride = MemoryLayout<UInt32>.stride
        guard data.count % indexStride == 0 else {
            throw EndureBuildingBufferError.invalidIndexByteCount(kind: kind, byteCount: data.count)
        }
        guard data.isEmpty == false else { return }
        let count = data.count / indexStride
        var maxIndex: UInt32 = 0
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for i in 0..<count {
                let idx = base.loadUnaligned(fromByteOffset: i * indexStride, as: UInt32.self)
                if idx > maxIndex { maxIndex = idx }
            }
        }
        guard Int(maxIndex) < vertexCount else {
            throw EndureBuildingBufferError.indexOutOfBounds(
                kind: kind,
                maxIndex: maxIndex,
                vertexCount: vertexCount
            )
        }
    }
}

/// Validation error thrown when procedural building vertex or index buffers do
/// not match the required 56-byte `EndureBuildingVertex` (v2) layout.
public enum EndureBuildingBufferError: Error, Equatable, LocalizedError, Sendable {
    /// `vertices.count` is not a multiple of `EndureBuildingVertex` stride (56 bytes).
    /// Legacy 48-byte v1 buffers (missing `wallUv`) are rejected loudly and never
    /// adapted or fabricated.
    case invalidVertexStride(byteCount: Int, expectedStride: Int, looksLikeLegacyV1: Bool)
    /// `opaqueIndices` or `contactIndices` byte count is not a multiple of 4 bytes (`UInt32`).
    case invalidIndexByteCount(kind: String, byteCount: Int)
    /// An index references a vertex beyond `vertices.count / 56` (also catches legacy
    /// 48-byte v1 buffers whose byte length is a common multiple of 48 and 56).
    case indexOutOfBounds(kind: String, maxIndex: UInt32, vertexCount: Int)

    public var errorDescription: String? {
        switch self {
        case let .invalidVertexStride(byteCount, expectedStride, looksLikeLegacyV1):
            let hint = looksLikeLegacyV1
                ? " (divisible by legacy 48-byte v1 stride; v1 fallback removed — wallUv is never fabricated)"
                : ""
            return "Invalid procedural building vertex buffer size \(byteCount) bytes: expected a multiple of \(expectedStride)-byte EndureBuildingVertex v2 stride\(hint)."
        case let .invalidIndexByteCount(kind, byteCount):
            return "Invalid procedural building \(kind) index buffer size \(byteCount) bytes: expected a multiple of 4-byte UInt32 stride."
        case let .indexOutOfBounds(kind, maxIndex, vertexCount):
            return "Procedural building \(kind) index \(maxIndex) out of bounds for \(vertexCount) v2 vertices (56-byte stride; possible legacy 48-byte v1 vertex buffer)."
        }
    }
}

/// Swift mirror of `EndureInstancedVertex` in `EndureUniforms.h` (36 bytes, 9 floats).
public struct EndureInstancedVertex: Equatable, Sendable {
    public var px: Float
    public var py: Float
    public var pz: Float
    public var nx: Float
    public var ny: Float
    public var nz: Float
    public var u: Float
    public var v: Float
    public var windFlex: Float

    public init(pos: SIMD3<Float>,
                normal: SIMD3<Float>,
                uv: SIMD2<Float>,
                windFlex: Float = 0) {
        self.px = pos.x
        self.py = pos.y
        self.pz = pos.z
        self.nx = normal.x
        self.ny = normal.y
        self.nz = normal.z
        self.u = uv.x
        self.v = uv.y
        self.windFlex = windFlex
    }
}

/// Swift mirror of `EndureInstance` in `endure_kits.metal` (80 bytes, 16-byte aligned).
/// Bit layout matches `endure-kits.wgsl` exactly:
/// bit 0 = nightLit, bit 1 = landmark, bit 2 = mirrored, bit 3 = highlighted, bit 4 = windEnabled.
public struct EndureInstanceRecord: Equatable, Sendable {
    public static let flagNightLit: UInt32    = 1 << 0
    public static let flagLandmark: UInt32    = 1 << 1
    public static let flagMirrored: UInt32    = 1 << 2
    public static let flagHighlighted: UInt32 = 1 << 3
    public static let flagWindEnabled: UInt32 = 1 << 4
    /// Alias of `flagWindEnabled` (`1 << 4`) matching `endure-kits.wgsl`.
    public static let flagWindFlex: UInt32    = flagWindEnabled

    public var model: simd_float4x4
    public var tintAndFlags: SIMD4<Float>

    public init(model: simd_float4x4, tint: SIMD3<Float> = SIMD3<Float>(1, 1, 1), flags: UInt32 = 0) {
        self.model = model
        self.tintAndFlags = SIMD4<Float>(tint.x, tint.y, tint.z, Float(flags))
    }
}

/// Swift mirror of `EndureWaterVertex` in `EndureUniforms.h` (40 bytes, 10 floats).
public struct EndureWaterVertex: Equatable, Sendable {
    public var px: Float
    public var py: Float
    public var pz: Float
    public var nx: Float
    public var ny: Float
    public var nz: Float
    public var r: Float
    public var g: Float
    public var b: Float
    public var materialId: Float

    public init(pos: SIMD3<Float>,
                normal: SIMD3<Float> = SIMD3<Float>(0, 1, 0),
                color: SIMD3<Float> = SIMD3<Float>(0.05, 0.25, 0.38),
                materialId: Float = 16) {
        self.px = pos.x
        self.py = pos.y
        self.pz = pos.z
        self.nx = normal.x
        self.ny = normal.y
        self.nz = normal.z
        self.r = color.x
        self.g = color.y
        self.b = color.z
        self.materialId = materialId
    }
}

/// Swift mirror of `EndureRouteVertex` in `EndureUniforms.h` (36 bytes, 9 floats).
public struct EndureRouteVertex: Equatable, Sendable {
    public var px: Float
    public var py: Float
    public var pz: Float
    public var u: Float
    public var v: Float
    public var r: Float
    public var g: Float
    public var b: Float
    public var a: Float

    public init(pos: SIMD3<Float>, uv: SIMD2<Float>, color: SIMD4<Float>) {
        self.px = pos.x
        self.py = pos.y
        self.pz = pos.z
        self.u = uv.x
        self.v = uv.y
        self.r = color.x
        self.g = color.y
        self.b = color.z
        self.a = color.w
    }
}

/// Swift mirror of `VolumeVertexIn` in `endure_overlays.metal` (44 bytes, 11 floats).
public struct EndureVolumeVertex: Equatable, Sendable {
    public var px: Float
    public var py: Float
    public var pz: Float
    public var nx: Float
    public var ny: Float
    public var nz: Float
    public var r: Float
    public var g: Float
    public var b: Float
    public var a: Float
    public var heightFrac: Float

    public init(pos: SIMD3<Float>, normal: SIMD3<Float>, color: SIMD4<Float>, heightFrac: Float = 0) {
        self.px = pos.x
        self.py = pos.y
        self.pz = pos.z
        self.nx = normal.x
        self.ny = normal.y
        self.nz = normal.z
        self.r = color.x
        self.g = color.y
        self.b = color.z
        self.a = color.w
        self.heightFrac = heightFrac
    }
}

/// Swift mirror of `LightningVertexIn` in `endure_weather.metal` (16 bytes, 4 floats).
struct EndureLightningVertex {
    var px: Float
    var py: Float
    var pz: Float
    var intensity: Float
}

/// Swift mirror of `CloudVertexIn` in `endure_weather.metal` (12 bytes, 3 packed floats).
struct EndureCloudDomeVertex {
    var px: Float
    var py: Float
    var pz: Float
}

/// Swift mirror of `RasterVertexIn` in `endure_raster_overlay.metal` (20 bytes, 5 packed floats).
struct EndureRasterOverlayVertex {
    var px: Float
    var py: Float
    var pz: Float
    var u: Float
    var v: Float
}

// MARK: - Tree-Pattern Kit Tile Structs (matched in EndureUniforms.h)

/// Swift mirror of `EndureKitVertex` in `EndureUniforms.h` (32 bytes, 8 floats, local Z-up metres).
public struct EndureKitVertex: Equatable, Sendable {
    public var px: Float
    public var py: Float
    public var pz: Float
    public var nx: Float
    public var ny: Float
    public var nz: Float
    public var u: Float
    public var v: Float

    public init(pos: SIMD3<Float>, normal: SIMD3<Float>, uv: SIMD2<Float>) {
        self.px = pos.x
        self.py = pos.y
        self.pz = pos.z
        self.nx = normal.x
        self.ny = normal.y
        self.nz = normal.z
        self.u = uv.x
        self.v = uv.y
    }
}

/// Swift mirror of `EndureKitTileInstance` in `EndureUniforms.h` (64 bytes, 16-byte aligned).
/// Holds a tile-local 3x4 affine transform in Z-up metres with grounded `tz` plus metadata.
public struct EndureKitTileInstance: Equatable, Sendable {
    public static let flagNightLit: UInt32 = 1 << 0

    public var row0: SIMD4<Float>
    public var row1: SIMD4<Float>
    public var row2: SIMD4<Float>
    public var meta: SIMD4<Float>

    public init(row0: SIMD4<Float>,
                row1: SIMD4<Float>,
                row2: SIMD4<Float>,
                flags: UInt32 = 0,
                seed: Float = 0) {
        self.row0 = row0
        self.row1 = row1
        self.row2 = row2
        self.meta = SIMD4<Float>(Float(flags), seed, 0, 0)
    }

    /// Initializes from a column-major 4x4 affine matrix already in tile-local Z-up metres.
    public init(zUpMatrix m: simd_float4x4, flags: UInt32 = 0, seed: Float = 0) {
        self.row0 = SIMD4<Float>(m.columns.0.x, m.columns.1.x, m.columns.2.x, m.columns.3.x)
        self.row1 = SIMD4<Float>(m.columns.0.y, m.columns.1.y, m.columns.2.y, m.columns.3.y)
        self.row2 = SIMD4<Float>(m.columns.0.z, m.columns.1.z, m.columns.2.z, m.columns.3.z)
        self.meta = SIMD4<Float>(Float(flags), seed, 0, 0)
    }
}

/// Contiguous instance slice inside a tile's immutable `EndureKitTileInstance` buffer
/// belonging to a single registered kit module.
public struct EndureKitTileRange: Equatable, Sendable {
    public var moduleKey: String
    public var firstInstance: Int
    public var instanceCount: Int

    public init(moduleKey: String, firstInstance: Int, instanceCount: Int) {
        self.moduleKey = moduleKey
        self.firstInstance = firstInstance
        self.instanceCount = instanceCount
    }
}

/// Computes the single-buffer byte layout for a kit module (following `TreeModelContents`):
/// vertices at offset 0, followed by 256-byte aligned `UInt32` `stdIndices` and `nightIndices`.
struct EndureKitModuleBufferLayout: Equatable, Sendable {
    static let blockAlignment = 256

    let vertexOffset: Int
    let vertexCount: Int
    let stdIndexOffset: Int
    let stdIndexCount: Int
    let nightIndexOffset: Int
    let nightIndexCount: Int
    let totalBytes: Int

    static func alignUp(_ value: Int, to alignment: Int) -> Int {
        guard alignment > 0 else { return value }
        let rem = value % alignment
        return rem == 0 ? value : value + (alignment - rem)
    }

    init(vertexCount: Int, stdIndexCount: Int, nightIndexCount: Int) {
        let vertexBytes = vertexCount * MemoryLayout<EndureKitVertex>.stride
        let stdIdxOffset = Self.alignUp(vertexBytes, to: Self.blockAlignment)
        let stdIdxBytes = stdIndexCount * MemoryLayout<UInt32>.stride
        let nightIdxOffset = Self.alignUp(stdIdxOffset + stdIdxBytes, to: Self.blockAlignment)
        let nightIdxBytes = nightIndexCount * MemoryLayout<UInt32>.stride
        let rawEnd = nightIdxOffset + nightIdxBytes

        self.vertexOffset = 0
        self.vertexCount = vertexCount
        self.stdIndexOffset = stdIdxOffset
        self.stdIndexCount = stdIndexCount
        self.nightIndexOffset = nightIdxOffset
        self.nightIndexCount = nightIndexCount
        self.totalBytes = max(Self.blockAlignment, Self.alignUp(rawEnd, to: 4))
    }

    /// Packs vertices + standard indices + night-lit indices into ONE immutable `MTLBuffer`.
    static func makeBuffer(device: MTLDevice,
                           label: String,
                           vertices: [EndureKitVertex],
                           stdIndices: [UInt32],
                           nightIndices: [UInt32]) -> (buffer: MTLBuffer, layout: EndureKitModuleBufferLayout)? {
        guard vertices.isEmpty == false, (stdIndices.isEmpty == false || nightIndices.isEmpty == false) else {
            return nil
        }
        let layout = EndureKitModuleBufferLayout(
            vertexCount: vertices.count,
            stdIndexCount: stdIndices.count,
            nightIndexCount: nightIndices.count
        )
        guard let buffer = device.makeBuffer(length: layout.totalBytes, options: .storageModeShared) else {
            return nil
        }
        buffer.label = label
        let dst = buffer.contents()
        memset(dst, 0, layout.totalBytes)

        vertices.withUnsafeBytes { raw in
            if let base = raw.baseAddress, raw.count > 0 {
                dst.advanced(by: layout.vertexOffset).copyMemory(from: base, byteCount: raw.count)
            }
        }
        if stdIndices.isEmpty == false {
            stdIndices.withUnsafeBytes { raw in
                if let base = raw.baseAddress, raw.count > 0 {
                    dst.advanced(by: layout.stdIndexOffset).copyMemory(from: base, byteCount: raw.count)
                }
            }
        }
        if nightIndices.isEmpty == false {
            nightIndices.withUnsafeBytes { raw in
                if let base = raw.baseAddress, raw.count > 0 {
                    dst.advanced(by: layout.nightIndexOffset).copyMemory(from: base, byteCount: raw.count)
                }
            }
        }
        return (buffer, layout)
    }

    /// Packs raw `.immkit` vertex + standard index + night index byte ranges into a single
    /// 256-byte-aligned `Data` buffer via direct `memcpy` (zero per-vertex CPU loop).
    static func packRawBytes(immKitData: Data,
                             entry: ImmKitModuleEntry) -> (data: Data, layout: EndureKitModuleBufferLayout)? {
        guard entry.vertexCount > 0, (entry.stdIndexCount > 0 || entry.nightIndexCount > 0) else {
            return nil
        }
        let vertexBytes = entry.vertexByteCount
        let stdBytes = entry.stdIndexByteCount
        let nightBytes = entry.nightIndexByteCount
        guard entry.vertexOffset + vertexBytes <= immKitData.count,
              (stdBytes == 0 || entry.stdIndexOffset + stdBytes <= immKitData.count),
              (nightBytes == 0 || entry.nightIndexOffset + nightBytes <= immKitData.count) else {
            return nil
        }
        let layout = EndureKitModuleBufferLayout(
            vertexCount: entry.vertexCount,
            stdIndexCount: entry.stdIndexCount,
            nightIndexCount: entry.nightIndexCount
        )
        var packed = Data(count: layout.totalBytes)
        packed.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.baseAddress else { return }
            immKitData.withUnsafeBytes { srcRaw in
                guard let src = srcRaw.baseAddress else { return }
                if vertexBytes > 0 {
                    dst.advanced(by: layout.vertexOffset)
                        .copyMemory(from: src.advanced(by: entry.vertexOffset), byteCount: vertexBytes)
                }
                if stdBytes > 0 {
                    dst.advanced(by: layout.stdIndexOffset)
                        .copyMemory(from: src.advanced(by: entry.stdIndexOffset), byteCount: stdBytes)
                }
                if nightBytes > 0 {
                    dst.advanced(by: layout.nightIndexOffset)
                        .copyMemory(from: src.advanced(by: entry.nightIndexOffset), byteCount: nightBytes)
                }
            }
        }
        return (packed, layout)
    }

    /// Creates ONE immutable `MTLBuffer` directly from a pre-packed raw `.immkit` module buffer
    /// (single `memcpy`, zero per-vertex CPU loop).
    static func makeBuffer(device: MTLDevice,
                           label: String,
                           packedData: Data,
                           layout: EndureKitModuleBufferLayout) -> (buffer: MTLBuffer, layout: EndureKitModuleBufferLayout)? {
        guard packedData.count >= layout.totalBytes, layout.totalBytes > 0 else {
            return nil
        }
        let buffer: MTLBuffer? = packedData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            let buf = device.makeBuffer(bytes: base, length: layout.totalBytes, options: .storageModeShared)
            buf?.label = label
            return buf
        }
        guard let buffer else { return nil }
        return (buffer, layout)
    }

    /// Creates ONE immutable `MTLBuffer` directly from raw byte ranges of an `.immkit` pack `Data`
    /// with zero per-vertex or per-index CPU loops.
    static func makeBuffer(device: MTLDevice,
                           label: String,
                           immKitData: Data,
                           entry: ImmKitModuleEntry) -> (buffer: MTLBuffer, layout: EndureKitModuleBufferLayout)? {
        guard entry.vertexCount > 0, (entry.stdIndexCount > 0 || entry.nightIndexCount > 0) else {
            return nil
        }
        let vertexBytes = entry.vertexByteCount
        let stdBytes = entry.stdIndexByteCount
        let nightBytes = entry.nightIndexByteCount
        guard entry.vertexOffset + vertexBytes <= immKitData.count,
              (stdBytes == 0 || entry.stdIndexOffset + stdBytes <= immKitData.count),
              (nightBytes == 0 || entry.nightIndexOffset + nightBytes <= immKitData.count) else {
            return nil
        }
        let layout = EndureKitModuleBufferLayout(
            vertexCount: entry.vertexCount,
            stdIndexCount: entry.stdIndexCount,
            nightIndexCount: entry.nightIndexCount
        )
        guard let buffer = device.makeBuffer(length: layout.totalBytes, options: .storageModeShared) else {
            return nil
        }
        buffer.label = label
        let dst = buffer.contents()
        memset(dst, 0, layout.totalBytes)
        immKitData.withUnsafeBytes { srcRaw in
            guard let src = srcRaw.baseAddress else { return }
            if vertexBytes > 0 {
                dst.advanced(by: layout.vertexOffset)
                    .copyMemory(from: src.advanced(by: entry.vertexOffset), byteCount: vertexBytes)
            }
            if stdBytes > 0 {
                dst.advanced(by: layout.stdIndexOffset)
                    .copyMemory(from: src.advanced(by: entry.stdIndexOffset), byteCount: stdBytes)
            }
            if nightBytes > 0 {
                dst.advanced(by: layout.nightIndexOffset)
                    .copyMemory(from: src.advanced(by: entry.nightIndexOffset), byteCount: nightBytes)
            }
        }
        return (buffer, layout)
    }

    /// Creates ONE immutable 256-byte-aligned `MTLBuffer` directly from an inflated, validated
    /// `.immkit` v2 module payload (`vertices || stdIndices || nightIndices`) via `copyMemory`
    /// with zero per-vertex or per-index CPU loops.
    static func makeBuffer(device: MTLDevice,
                           label: String,
                           immKitV2RawPayload rawPayload: Data,
                           vertexCount: Int,
                           stdIndexCount: Int,
                           nightIndexCount: Int) -> (buffer: MTLBuffer, layout: EndureKitModuleBufferLayout)? {
        guard vertexCount > 0,
              stdIndexCount >= 0,
              nightIndexCount >= 0,
              (stdIndexCount > 0 || nightIndexCount > 0) else {
            return nil
        }
        let vertexBytes = vertexCount * MemoryLayout<EndureKitVertex>.stride
        let stdBytes = stdIndexCount * MemoryLayout<UInt32>.stride
        let nightBytes = nightIndexCount * MemoryLayout<UInt32>.stride
        guard rawPayload.count == vertexBytes + stdBytes + nightBytes else {
            return nil
        }
        let layout = EndureKitModuleBufferLayout(
            vertexCount: vertexCount,
            stdIndexCount: stdIndexCount,
            nightIndexCount: nightIndexCount
        )
        guard let buffer = device.makeBuffer(length: layout.totalBytes, options: .storageModeShared) else {
            return nil
        }
        buffer.label = label
        let dst = buffer.contents()
        memset(dst, 0, layout.totalBytes)
        rawPayload.withUnsafeBytes { srcRaw in
            guard let src = srcRaw.baseAddress else { return }
            if vertexBytes > 0 {
                dst.advanced(by: layout.vertexOffset)
                    .copyMemory(from: src, byteCount: vertexBytes)
            }
            if stdBytes > 0 {
                dst.advanced(by: layout.stdIndexOffset)
                    .copyMemory(from: src.advanced(by: vertexBytes), byteCount: stdBytes)
            }
            if nightBytes > 0 {
                dst.advanced(by: layout.nightIndexOffset)
                    .copyMemory(from: src.advanced(by: vertexBytes + stdBytes), byteCount: nightBytes)
            }
        }
        return (buffer, layout)
    }
}

// MARK: - Vertex Descriptors

enum EndureVertexDescriptors {
    static func building() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float3
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.attributes[2].format = .float2
        vd.attributes[2].offset = 24
        vd.attributes[2].bufferIndex = 0

        vd.attributes[3].format = .float2
        vd.attributes[3].offset = 32
        vd.attributes[3].bufferIndex = 0

        vd.attributes[4].format = .float4
        vd.attributes[4].offset = 40
        vd.attributes[4].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureBuildingVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func instanced() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float3
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.attributes[2].format = .float2
        vd.attributes[2].offset = 24
        vd.attributes[2].bufferIndex = 0

        vd.attributes[3].format = .float
        vd.attributes[3].offset = 32
        vd.attributes[3].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureInstancedVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func water() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float3
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.attributes[2].format = .float3
        vd.attributes[2].offset = 24
        vd.attributes[2].bufferIndex = 0

        vd.attributes[3].format = .float
        vd.attributes[3].offset = 36
        vd.attributes[3].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureWaterVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func route() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float2
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.attributes[2].format = .float4
        vd.attributes[2].offset = 20
        vd.attributes[2].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureRouteVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func volume() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float3
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.attributes[2].format = .float4
        vd.attributes[2].offset = 24
        vd.attributes[2].bufferIndex = 0

        vd.attributes[3].format = .float
        vd.attributes[3].offset = 40
        vd.attributes[3].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureVolumeVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func cloudDome() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureCloudDomeVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func rasterOverlay() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float2
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureRasterOverlayVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func lightning() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureLightningVertex>.stride
        vd.layouts[0].stepFunction = .perVertex
        return vd
    }

    static func kitTile() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        // Buffer 0: per-vertex EndureKitVertex (32 bytes)
        vd.attributes[0].format = .float3
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float3
        vd.attributes[1].offset = 12
        vd.attributes[1].bufferIndex = 0

        vd.attributes[2].format = .float2
        vd.attributes[2].offset = 24
        vd.attributes[2].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureKitVertex>.stride
        vd.layouts[0].stepFunction = .perVertex

        // Buffer 1: per-instance EndureKitTileInstance (64 bytes)
        vd.attributes[3].format = .float4
        vd.attributes[3].offset = 0
        vd.attributes[3].bufferIndex = 1

        vd.attributes[4].format = .float4
        vd.attributes[4].offset = 16
        vd.attributes[4].bufferIndex = 1

        vd.attributes[5].format = .float4
        vd.attributes[5].offset = 32
        vd.attributes[5].bufferIndex = 1

        vd.attributes[6].format = .float4
        vd.attributes[6].offset = 48
        vd.attributes[6].bufferIndex = 1

        vd.layouts[1].stride = MemoryLayout<EndureKitTileInstance>.stride
        vd.layouts[1].stepFunction = .perInstance
        return vd
    }

    static func lightInstance() -> MTLVertexDescriptor {
        let vd = MTLVertexDescriptor()
        vd.attributes[0].format = .float4
        vd.attributes[0].offset = 0
        vd.attributes[0].bufferIndex = 0

        vd.attributes[1].format = .float4
        vd.attributes[1].offset = 16
        vd.attributes[1].bufferIndex = 0

        vd.layouts[0].stride = MemoryLayout<EndureLightInstance>.stride
        vd.layouts[0].stepFunction = .perInstance
        return vd
    }
}
