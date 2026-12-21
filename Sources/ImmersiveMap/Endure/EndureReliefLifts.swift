// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Foundation
import Metal
import simd

/// Resolves the exact `PlaceTile.displacement` terrain tile that draws the ground
/// under an Endure tile (`z = 15`), model tile (`z = 14...16`), or geographic point,
/// so every standing Endure layer and landmark samples the SAME `R16Float` heightmap
/// texture and revision as the drawn ground.
enum EndureReliefResolver {
    /// Matches `tile` to the visible ground placement covering it (exact match,
    /// finest covering ancestor, or finest child with `displacement.z <= tile.z`)
    /// and returns `placement.displacement`, falling back to
    /// `relief.displacementSource(for: tile, targetZoom: tile.z)` when outside
    /// visible ground placements.
    static func displacement(for tile: Tile,
                             placements: [PlaceTile],
                             relief: GroundReliefFrame) -> Tile? {
        guard relief.isActive else { return nil }
        var bestExact: Tile?
        var bestAncestor: (placeZoom: Int, displacement: Tile)?
        var bestChild: Tile?

        for placement in placements where placement.isHorizonBackdrop == false {
            guard let rawDisp = placement.displacement else { continue }
            let placeTile = placement.placeIn.tile
            let disp = rawDisp.z <= tile.z ? rawDisp : rawDisp.findParentTile(atZoom: tile.z)
            guard let disp else { continue }

            if placeTile == tile {
                if disp.z > (bestExact?.z ?? -1) {
                    bestExact = disp
                }
            } else if placeTile.z < tile.z, tile.findParentTile(atZoom: placeTile.z) == placeTile {
                if bestAncestor == nil
                    || placeTile.z > bestAncestor!.placeZoom
                    || (placeTile.z == bestAncestor!.placeZoom && disp.z > bestAncestor!.displacement.z) {
                    bestAncestor = (placeTile.z, disp)
                }
            } else if placeTile.z > tile.z, placeTile.findParentTile(atZoom: tile.z) == tile {
                if disp.z > (bestChild?.z ?? -1) {
                    bestChild = disp
                }
            }
        }

        if let bestExact { return bestExact }
        if let bestAncestor { return bestAncestor.displacement }
        if let bestChild { return bestChild }

        let fallback = relief.displacementSource(for: tile, targetZoom: tile.z)
        return fallback.z <= tile.z ? fallback : fallback.findParentTile(atZoom: tile.z)
    }

    /// Exact WebMercator tile side length in ground metres at the tile's mid-latitude:
    /// `40_075_016.686 * cos(midLat) / 2^z`.
    static func tileSizeMeters(for tile: Tile) -> Float {
        let count = Double(1 << max(0, tile.z))
        let midNormY = (Double(tile.y) + 0.5) / count
        let midLatRad = ImmersiveMapProjection.latitude(fromNormalizedWorldY: midNormY)
        return Float(ImmersiveMapProjection.earthCircumferenceMeters * max(cos(midLatRad), 1e-6) / count)
    }

    /// Parses `"z/x/y"` from an Endure tile key if valid; otherwise derives the tile
    /// at `defaultZoom` (15) from the tile's SW corner `(swLat, swLng)`.
    static func tileForEndureKey(_ key: String,
                                 swLat: Double,
                                 swLng: Double,
                                 defaultZoom: Int = 15) -> Tile {
        let parts = key.split(separator: "/")
        if parts.count == 3,
           let z = Int(parts[0]),
           let x = Int(parts[1]),
           let y = Int(parts[2]),
           z >= 0, z <= 22 {
            let side = 1 << z
            if x >= 0, x < side, y >= 0, y < side {
                return Tile(x: x, y: y, z: z)
            }
        }
        let z = max(0, min(defaultZoom, 22))
        let halfTileNorm = 0.5 / Double(1 << z)
        let swNorm = ImmersiveMapProjection.worldMercator(
            latitude: swLat * .pi / 180.0,
            longitude: swLng * .pi / 180.0
        )
        // SW corner sits on the west edge (x/2^z) and south edge ((y+1)/2^z);
        // step half a tile NE (normalized Y decreases northwards) to land at tile center.
        let centerNorm = SIMD2<Double>(
            ImmersiveMapProjection.wrapNormalizedWorldX(swNorm.x + halfTileNorm),
            ImmersiveMapProjection.clampNormalizedWorldY(swNorm.y - halfTileNorm)
        )
        return Tile.containing(normalizedWorld: centerNorm, zoom: z)
    }

    /// Builds `EndureBuildingReliefUniforms` (`frame` first, `displacementSubrect` second)
    /// for procedural buildings & contact rings, or `.disabled` when relief is inactive or pending.
    static func reliefUniforms(for tile: Tile,
                               ground: GroundRelief?,
                               frame: GroundReliefFrame?,
                               aux: Float = 0) -> EndureBuildingReliefUniforms {
        guard let frame, frame.isActive, frame.strength > 0.0001, frame.worldUnitsPerMetre > 0,
              let ground else {
            return .disabled
        }
        let tileSizeM = max(tileSizeMeters(for: tile), 1.0)
        return EndureBuildingReliefUniforms(
            frame: SIMD4<Float>(frame.worldUnitsPerMetre, frame.datumMetres, frame.strength, aux),
            displacementSubrect: SIMD4<Float>(ground.origin.x, ground.origin.y, ground.scale, tileSizeM)
        )
    }

    /// Builds `EndureSurfaceReliefUniforms` (`subrect` first, `frame` second)
    /// for kit tiles (`endure_kit_tiles.metal`) and water tiles (`endure_water.metal`),
    /// or `.disabled` when relief is inactive or pending.
    static func surfaceReliefUniforms(for tile: Tile,
                                      ground: GroundRelief?,
                                      frame: GroundReliefFrame?,
                                      aux: Float = 0) -> EndureSurfaceReliefUniforms {
        guard let frame, frame.isActive, frame.strength > 0.0001, frame.worldUnitsPerMetre > 0,
              let ground else {
            return .disabled
        }
        let tileSizeM = max(tileSizeMeters(for: tile), 1.0)
        return EndureSurfaceReliefUniforms(
            subrect: SIMD4<Float>(ground.origin.x, ground.origin.y, ground.scale, tileSizeM),
            frame: SIMD4<Float>(frame.worldUnitsPerMetre, frame.datumMetres, frame.strength, aux)
        )
    }

    /// Samples the exact displacement terrain height (metres) under `(latitude, longitude)`
    /// using the covering `PlaceTile.displacement`, returning the terrain identity and
    /// weld revision for per-instance caching.
    static func sampleGroundMeters(latitude: Double,
                                   longitude: Double,
                                   placements: [PlaceTile],
                                   relief: GroundReliefFrame) -> (metres: Float, terrain: ObjectIdentifier, revision: UInt64)? {
        guard relief.isActive else { return nil }
        let norm = ImmersiveMapProjection.worldMercator(
            latitude: latitude * .pi / 180.0,
            longitude: longitude * .pi / 180.0
        )
        let tile = Tile.containing(normalizedWorld: norm, zoom: 15)
        guard let disp = displacement(for: tile, placements: placements, relief: relief),
              let ground = relief.relief(for: tile, terrain: disp) else {
            return nil
        }
        let tilesCount = Double(1 << tile.z)
        let u = Float(norm.x * tilesCount - Double(tile.x))
        let v = Float(norm.y * tilesCount - Double(tile.y))
        let metres = ground.metres(atTileUV: SIMD2<Float>(u, v))
        return (metres, ObjectIdentifier(ground.terrain), ground.terrain.revision)
    }
}

/// Per-tile GPU lift buffer cache for Endure procedural buildings, mirroring
/// `BuildingReliefLifts.swift`: each building gets `(upperLiftM, baseLiftM)` in
/// terrain metres so roofs/walls stay level on slopes while bases skirt below
/// the lowest footprint corner (`wallUv.y < 0` basement stone band).
final class EndureBuildingReliefLifts {
    struct Entry {
        let tile: Tile
        let tileRevision: UInt64
        let terrain: ObjectIdentifier
        let terrainRevision: UInt64
        let count: Int
        let buffer: MTLBuffer
        let lifts: [SIMD2<Float>]
        let upperLifts: [Float]
    }

    struct ResolvedTileLift {
        let buffer: MTLBuffer?
        let liftCount: Int
        let ground: GroundRelief?
        let uniforms: EndureReliefLiftUniforms
        let upperLifts: [Float]
    }

    private var entriesByKey: [String: Entry] = [:]

    /// Computes `(upperLiftM, baseLiftM)` in terrain metres for each building
    /// described by `buildingAnchors` (6 floats per building:
    /// `[centroidEastM, centroidNorthM, minEastM, minNorthM, maxEastM, maxNorthM]`).
    static func computeLifts(buildingAnchors: [Float],
                             tile: Tile,
                             ground: GroundRelief) -> [SIMD2<Float>] {
        let count = buildingAnchors.count / 6
        guard count > 0 else { return [] }
        let tileSizeM = max(EndureReliefResolver.tileSizeMeters(for: tile), 1.0)
        let invTileSize = 1.0 / tileSizeM

        @inline(__always)
        func sample(_ eastM: Float, _ northM: Float) -> Float {
            let u = min(max(eastM * invTileSize, 0.0), 1.0)
            let v = min(max(1.0 - northM * invTileSize, 0.0), 1.0)
            return ground.metres(atTileUV: SIMD2<Float>(u, v))
        }

        var result: [SIMD2<Float>] = []
        result.reserveCapacity(count)
        for i in 0..<count {
            let base = i * 6
            let cEast = buildingAnchors[base]
            let cNorth = buildingAnchors[base + 1]
            let minE = buildingAnchors[base + 2]
            let minN = buildingAnchors[base + 3]
            let maxE = buildingAnchors[base + 4]
            let maxN = buildingAnchors[base + 5]

            let centroidM = sample(cEast, cNorth)
            let c0 = sample(minE, minN)
            let c1 = sample(maxE, minN)
            let c2 = sample(minE, maxN)
            let c3 = sample(maxE, maxN)
            let minCorner = min(min(c0, c1), min(c2, c3))
            let maxCorner = max(max(c0, c1), max(c2, c3))

            let upperLiftM: Float
            let baseLiftM: Float
            if maxCorner - minCorner > 0.5 {
                upperLiftM = maxCorner
                baseLiftM = minCorner - 1.0
            } else {
                upperLiftM = centroidM
                baseLiftM = minCorner - 0.15
            }
            result.append(SIMD2<Float>(upperLiftM, baseLiftM))
        }
        return result
    }

    /// Resolves and caches per-building lift buffers for all active procedural
    /// building tiles this frame, pruning tiles no longer present or when relief is off.
    func update(tiles: [(key: String, tile: Tile, revision: UInt64, buildingAnchors: [Float])],
                placements: [PlaceTile],
                relief frame: GroundReliefFrame?,
                device: MTLDevice) -> [String: ResolvedTileLift] {
        guard let frame, frame.isActive else {
            entriesByKey.removeAll()
            var disabled: [String: ResolvedTileLift] = [:]
            disabled.reserveCapacity(tiles.count)
            for item in tiles {
                disabled[item.key] = ResolvedTileLift(
                    buffer: nil,
                    liftCount: 0,
                    ground: nil,
                    uniforms: .disabled,
                    upperLifts: []
                )
            }
            return disabled
        }

        var kept: [String: Entry] = [:]
        kept.reserveCapacity(tiles.count)
        var resolved: [String: ResolvedTileLift] = [:]
        resolved.reserveCapacity(tiles.count)

        for item in tiles {
            guard let disp = EndureReliefResolver.displacement(for: item.tile, placements: placements, relief: frame),
                  let ground = frame.relief(for: item.tile, terrain: disp) else {
                resolved[item.key] = ResolvedTileLift(
                    buffer: nil,
                    liftCount: 0,
                    ground: nil,
                    uniforms: .disabled,
                    upperLifts: []
                )
                continue
            }

            let count = item.buildingAnchors.count / 6
            guard count > 0 else {
                let uniforms = EndureReliefResolver.reliefUniforms(for: item.tile, ground: ground, frame: frame, aux: 0)
                resolved[item.key] = ResolvedTileLift(
                    buffer: nil,
                    liftCount: 0,
                    ground: ground,
                    uniforms: uniforms,
                    upperLifts: []
                )
                continue
            }

            let terrainId = ObjectIdentifier(ground.terrain)
            let terrainRev = ground.terrain.revision

            if let cached = entriesByKey[item.key],
               cached.tile == item.tile,
               cached.tileRevision == item.revision,
               cached.terrain == terrainId,
               cached.terrainRevision == terrainRev,
               cached.count == count {
                kept[item.key] = cached
                let uniforms = EndureReliefResolver.reliefUniforms(for: item.tile, ground: ground, frame: frame, aux: Float(count))
                resolved[item.key] = ResolvedTileLift(
                    buffer: cached.buffer,
                    liftCount: count,
                    ground: ground,
                    uniforms: uniforms,
                    upperLifts: cached.upperLifts
                )
                continue
            }

            let lifts = Self.computeLifts(buildingAnchors: item.buildingAnchors, tile: item.tile, ground: ground)
            let byteCount = lifts.count * MemoryLayout<SIMD2<Float>>.stride
            guard byteCount > 0,
                  let buffer = lifts.withUnsafeBytes({ raw -> MTLBuffer? in
                      guard let base = raw.baseAddress else { return nil }
                      let buf = device.makeBuffer(bytes: base, length: byteCount, options: .storageModeShared)
                      buf?.label = "EndureBldgLifts \(item.key)"
                      return buf
                  }) else {
                let uniforms = EndureReliefResolver.reliefUniforms(for: item.tile, ground: ground, frame: frame, aux: 0)
                resolved[item.key] = ResolvedTileLift(
                    buffer: nil,
                    liftCount: 0,
                    ground: ground,
                    uniforms: uniforms,
                    upperLifts: []
                )
                continue
            }

            let upperLifts = lifts.map(\.x)
            let entry = Entry(
                tile: item.tile,
                tileRevision: item.revision,
                terrain: terrainId,
                terrainRevision: terrainRev,
                count: count,
                buffer: buffer,
                lifts: lifts,
                upperLifts: upperLifts
            )
            kept[item.key] = entry
            let uniforms = EndureReliefResolver.reliefUniforms(for: item.tile, ground: ground, frame: frame, aux: Float(count))
            resolved[item.key] = ResolvedTileLift(
                buffer: buffer,
                liftCount: count,
                ground: ground,
                uniforms: uniforms,
                upperLifts: upperLifts
            )
        }

        entriesByKey = kept
        return resolved
    }

    var cachedBufferCount: Int {
        entriesByKey.count
    }

    var cachedGpuBytes: Int {
        entriesByKey.values.reduce(0) { $0 + $1.buffer.length }
    }

    func removeAll() {
        entriesByKey.removeAll()
    }
}

/// Per-instance terrain elevation cache keyed by `(lat, lng, terrainId, revision)`
/// for `EndureInstanceInput.relativeToGround == true` props, trees, and landmarks.
final class EndurePropGroundCache {
    private struct CacheKey: Hashable {
        let latBits: UInt64
        let lngBits: UInt64
        let terrain: ObjectIdentifier
        let revision: UInt64
    }

    private var values: [CacheKey: Float] = [:]
    private var nextValues: [CacheKey: Float] = [:]

    func beginFrame(isReliefActive: Bool) {
        if !isReliefActive {
            values.removeAll()
            nextValues.removeAll()
            return
        }
        nextValues.removeAll(keepingCapacity: true)
    }

    func sample(latitude: Double,
                longitude: Double,
                placements: [PlaceTile],
                relief: GroundReliefFrame) -> Float? {
        guard relief.isActive else { return nil }
        let norm = ImmersiveMapProjection.worldMercator(
            latitude: latitude * .pi / 180.0,
            longitude: longitude * .pi / 180.0
        )
        let tile = Tile.containing(normalizedWorld: norm, zoom: 15)
        guard let disp = EndureReliefResolver.displacement(for: tile, placements: placements, relief: relief),
              let ground = relief.relief(for: tile, terrain: disp) else {
            return nil
        }
        let key = CacheKey(
            latBits: latitude.bitPattern,
            lngBits: longitude.bitPattern,
            terrain: ObjectIdentifier(ground.terrain),
            revision: ground.terrain.revision
        )
        if let cached = values[key] {
            nextValues[key] = cached
            return cached
        }
        let tilesCount = Double(1 << tile.z)
        let u = Float(norm.x * tilesCount - Double(tile.x))
        let v = Float(norm.y * tilesCount - Double(tile.y))
        let metres = ground.metres(atTileUV: SIMD2<Float>(u, v))
        nextValues[key] = metres
        return metres
    }

    func endFrame() {
        swap(&values, &nextValues)
        nextValues.removeAll(keepingCapacity: true)
    }

    func removeAll() {
        values.removeAll()
        nextValues.removeAll()
    }
}
