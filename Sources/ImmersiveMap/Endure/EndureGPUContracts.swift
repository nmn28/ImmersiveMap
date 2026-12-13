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

    public init(sunDirAndNight: SIMD4<Float> = SIMD4<Float>(0.45, 0.78, 0.43, 0.0),
                sunColorAndDusk: SIMD4<Float> = SIMD4<Float>(1.0, 0.96, 0.88, 0.0),
                ambientColorAndHour: SIMD4<Float> = SIMD4<Float>(0.42, 0.48, 0.56, 13.0),
                fogColorAndNear: SIMD4<Float> = SIMD4<Float>(0.76, 0.85, 0.94, 450.0),
                fogParams: SIMD4<Float> = SIMD4<Float>(2400.0, 0.0, 0.0, 0.0),
                fxParams: SIMD4<Float> = SIMD4<Float>(0.45, 0.35, 0.0, -1.0),
                avatarCutout: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 1.0, 0.0),
                waterParams0: SIMD4<Float> = SIMD4<Float>(0.0, 0.0, 0.0, 0.0),
                waterParams1: SIMD4<Float> = SIMD4<Float>(3.0, 0.4, 0.0, 0.0),
                windVecAndPad: SIMD4<Float> = SIMD4<Float>(0.7071, -0.7071, 1.0, 0.0)) {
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

/// Swift mirror of `EndureTileTransformUniforms` in `EndureUniforms.h` (160 bytes).
struct EndureTileTransformUniforms {
    var mvp: simd_float4x4
    var modelToWorld: simd_float4x4
    var cameraLocalPos: SIMD4<Float>
    var tileWorldOffset: SIMD4<Float>
}

/// Swift mirror of `EndureWeatherUniforms` in `EndureWeather.metal` (112 bytes).
struct EndureWeatherUniforms {
    var viewProj: simd_float4x4
    var cameraPosAndMode: SIMD4<Float>
    var cameraRightAndPower: SIMD4<Float>
    var cameraUpAndScale: SIMD4<Float>
}

/// Swift mirror of `EndureRouteUniforms` in `EndureOverlays.metal` (48 bytes).
struct EndureRouteUniforms {
    var activeColor: SIMD4<Float>
    var remainingColor: SIMD4<Float>
    var glowParams: SIMD4<Float>
}

/// Swift mirror of `EndureUserLocationUniforms` in `EndureOverlays.metal` (112 bytes).
struct EndureUserLocationUniforms {
    var mvp: simd_float4x4
    var centerAndHalfExtent: SIMD4<Float>
    var radiiAndHeading: SIMD4<Float>
    var colorAndMode: SIMD4<Float>
}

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

/// Swift mirror of `EndureInstanceRecord` in `EndureUniforms.h` (80 bytes, 16-byte aligned).
public struct EndureInstanceRecord: Equatable, Sendable {
    public static let flagNightLit: UInt32    = 1 << 0
    public static let flagLandmark: UInt32    = 1 << 1
    public static let flagHighlighted: UInt32 = 1 << 2
    public static let flagWindFlex: UInt32    = 1 << 3
    public static let flagHasTexture: UInt32  = 1 << 4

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

/// Swift mirror of `EndureVolumeVertex` in `EndureUniforms.h` (40 bytes, 10 floats).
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

    public init(pos: SIMD3<Float>, normal: SIMD3<Float>, color: SIMD4<Float>) {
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
    }
}

/// Swift mirror of `EndureLightningVertexIn` in `EndureWeather.metal` (16 bytes, 4 floats).
struct EndureLightningVertex {
    var px: Float
    var py: Float
    var pz: Float
    var intensity: Float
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

        vd.layouts[0].stride = MemoryLayout<EndureVolumeVertex>.stride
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
}
