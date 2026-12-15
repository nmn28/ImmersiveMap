// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Foundation
import simd

// The `SceneModels` folder: the engine-side model and CPU presentation of 3D
// models anchored at coordinates, from the public descriptor to the per-frame
// presentation state (position, orientation, scale, altitude, the flight
// along an `ImmersiveMapGeoPath` through the shared sampler in `Geo`) and the
// hit volumes `Selection` resolves a tap against, plus the Model I/O
// loading, the meshes, the pipeline, the shader and the drawer. No map tile,
// style or label logic and no views.
//
// A scene model is a local file: its source is a file URL
// and nothing here fetches them. The one part of the folder that reaches a
// network is `ModelTiles`, the models of a model archive: its format
// (`ModelTileContents`), the archive and disk cache behind it
// (`ModelTileSource`), the store that loads and releases tiles with the
// camera (`ModelTileStore`), and its own pipeline, drawer and subsystem.
// A tile's models are one mesh in the tile's own space, placed like the
// map's buildings of that tile and not by `SceneModelAnchorMath`. It shares
// the frame state with the scene models, and nothing with the map's tile
// loading: a model tile is requested, cached and released on its own.

/// A 3D model (USDZ or OBJ, loaded via Model I/O) anchored at a geographic
/// coordinate. Rendered inside the map world pass in flat, globe, and the
/// morph between them. Sized in real-world meters with the Web-Mercator
/// convention: together with the surrounding map geometry the model inflates
/// by 1/cos(latitude) toward the poles.
public struct ImmersiveMapSceneModel: Identifiable, Equatable, Sendable {
    /// Asset-space bounding box of a loaded scene model in asset units (metres,
    /// before the Y-up to Z-up anchor rotation).
    public struct Bounds: Equatable, Sendable {
        public let minimum: SIMD3<Float>
        public let maximum: SIMD3<Float>

        public init(minimum: SIMD3<Float>, maximum: SIMD3<Float>) {
            self.minimum = minimum
            self.maximum = maximum
        }

        /// Vertical offset in asset units (metres) needed to lift a model whose
        /// lowest point sits below `y = 0` so its feet rest on the ground surface.
        public var footOffsetMeters: Float {
            max(0, -minimum.y)
        }
    }

    /// Location or in-memory payload of a model asset. Supports local file URLs
    /// (USDZ, OBJ, or skinned GLB) and in-memory `.glb` `Data`. The engine
    /// performs no networking. Models sharing a source share one loaded mesh.
    public struct Source: Hashable, Sendable {
        enum Storage: Sendable {
            case file(URL)
            case glbData(Data)
        }

        public let url: URL
        let storage: Storage

        public init(url: URL) {
            self.url = url
            self.storage = .file(url)
        }

        /// Resolves a bundle resource (for example `("biplane", "usdz")` or
        /// `("avatar", "glb")`) to its file URL; nil when the resource is missing.
        public init?(resource name: String, withExtension ext: String, in bundle: Bundle = .main) {
            guard let url = bundle.url(forResource: name, withExtension: ext) else {
                return nil
            }
            self.url = url
            self.storage = .file(url)
        }

        /// Creates a skinned GLB model source from in-memory binary `.glb` data.
        /// Models sharing `cacheKey` (or identical bytes when `cacheKey` is nil)
        /// share one loaded GPU mesh.
        public init(glbData data: Data, cacheKey: String? = nil) {
            let resolvedKey = cacheKey ?? Self.contentKey(for: data)
            let encoded = resolvedKey.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? UUID().uuidString
            self.url = URL(string: "immersivemap-glb://memory/\(encoded)")!
            self.storage = .glbData(data)
        }

        /// Convenience factory for a local `.glb` file URL.
        public static func glb(url: URL) -> Source {
            Source(url: url)
        }

        /// Convenience factory for in-memory `.glb` data.
        public static func glb(data: Data, cacheKey: String? = nil) -> Source {
            Source(glbData: data, cacheKey: cacheKey)
        }

        public static func == (lhs: Source, rhs: Source) -> Bool {
            lhs.url == rhs.url
        }

        public func hash(into hasher: inout Hasher) {
            hasher.combine(url)
        }

        private static func contentKey(for data: Data) -> String {
            var h1: UInt64 = 0xcbf2_9ce4_8422_2325
            var h2: UInt64 = 0x0000_0100_0000_01b3
            for byte in data {
                h1 ^= UInt64(byte)
                h1 &*= 0x0000_0100_0000_01b3
                h2 &+= UInt64(byte)
                h2 ^= h2 >> 17
                h2 &*= 0xbf58_476d_1ce4_e5b9
            }
            return String(format: "%016llx%016llx-%llu", h1, h2, UInt64(data.count))
        }
    }

    public var id: UInt64
    public var source: Source
    public var coordinate: GeoCoordinate
    /// Offset above the map surface along the local up vector, in meters.
    public var altitudeMeters: Double
    /// Rotation about the local up axis, clockwise from north, in degrees.
    public var headingDegrees: Double
    /// Rotation about the local east axis, in degrees.
    public var pitchDegrees: Double
    /// Rotation about the model's forward axis, in degrees.
    public var rollDegrees: Double
    /// Multiplier over real-world meters. Model I/O does not expose the USD
    /// stage `metersPerUnit`, so one asset unit is presented as one meter.
    public var scale: Double
    /// When set, the asset is uniformly rescaled so the largest extent of its
    /// bounding box spans this many meters (applied before `scale`).
    public var fitDiameterMeters: Double?
    /// Whether the model cuts into the ground where it stands. A model sunk
    /// below the surface (a negative `altitudeMeters`) would otherwise show
    /// its underground part through the ground from every side. With this on, the part below the surface
    /// is shown only where it is seen through the model's own outline on the
    /// ground, as if the ground were dug out under the model and left whole
    /// around it: an open pit, a sunken court, a half-buried hall. Off, the
    /// model is drawn as it is.
    public var cutsIntoGround: Bool

    public init(id: UInt64,
                source: Source,
                coordinate: GeoCoordinate,
                altitudeMeters: Double = 0,
                headingDegrees: Double = 0,
                pitchDegrees: Double = 0,
                rollDegrees: Double = 0,
                scale: Double = 1,
                fitDiameterMeters: Double? = nil,
                cutsIntoGround: Bool = false) {
        self.id = id
        self.source = source
        self.coordinate = coordinate
        self.altitudeMeters = altitudeMeters
        self.headingDegrees = headingDegrees
        self.pitchDegrees = pitchDegrees
        self.rollDegrees = rollDegrees
        self.scale = scale
        self.fitDiameterMeters = fitDiameterMeters
        self.cutsIntoGround = cutsIntoGround
    }
}
