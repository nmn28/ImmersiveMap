// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

@testable import ImmersiveMap
import Metal
@testable import ModelTileFormat
import ModelTileFormatTestSupport
import simd
import XCTest

final class ModelTileLandmarkHorizonTests: XCTestCase {
    private typealias Wanted = ModelTileRenderSubsystem.WantedTile

    // MARK: - Landmark ID & Index Range Partitioning

    func testIsLandmarkModelIDMatchesBakedPrefixOnly() {
        XCTAssertTrue(ModelTileMesh.isLandmarkModelID("lmk_transamerica"))
        XCTAssertTrue(ModelTileMesh.isLandmarkModelID("lmk_eiffel_tower"))
        XCTAssertTrue(ModelTileMesh.isLandmarkModelID("lmk_"))

        XCTAssertFalse(ModelTileMesh.isLandmarkModelID("photo_12345"))
        XCTAssertFalse(ModelTileMesh.isLandmarkModelID("cc0_building_42"))
        XCTAssertFalse(ModelTileMesh.isLandmarkModelID("bolshoi"))
        XCTAssertFalse(ModelTileMesh.isLandmarkModelID("LMK_uppercase"))
        XCTAssertFalse(ModelTileMesh.isLandmarkModelID("prefix_lmk_1"))
        XCTAssertFalse(ModelTileMesh.isLandmarkModelID(""))
    }

    func testPartitionIndexRangesCoalescesAdjacentRangesAndSeparatesInterleavedClasses() {
        func model(_ id: String, first: Int, count: Int) -> ModelTileContents.Model {
            ModelTileContents.Model(id: id,
                                    replacedBuildings: [],
                                    firstIndex: first,
                                    indexCount: count,
                                    boundsMinimum: .zero,
                                    boundsMaximum: .one)
        }

        // Intentionally unsorted by firstIndex to verify sorting before coalescing.
        let models = [
            model("lmk_b", first: 36, count: 12),
            model("photo_1", first: 0, count: 6),
            model("photo_2", first: 6, count: 6),
            model("lmk_a", first: 12, count: 9),
            model("cc0_house", first: 21, count: 15),
            model("lmk_c", first: 48, count: 6)
        ]

        let partitioned = ModelTileMesh.partitionIndexRanges(models: models, totalIndexCount: 54)
        XCTAssertEqual(partitioned.regular, [0..<12, 21..<36])
        XCTAssertEqual(partitioned.landmark, [12..<21, 36..<54])
    }

    func testPartitionIndexRangesFallsBackToRegularWhenModelsListIsEmpty() {
        let partitioned = ModelTileMesh.partitionIndexRanges(models: [], totalIndexCount: 120)
        XCTAssertEqual(partitioned.regular, [0..<120])
        XCTAssertTrue(partitioned.landmark.isEmpty)

        let empty = ModelTileMesh.partitionIndexRanges(models: [], totalIndexCount: 0)
        XCTAssertTrue(empty.regular.isEmpty)
        XCTAssertTrue(empty.landmark.isEmpty)
    }

    func testModelTileMeshSeparatesLandmarkRangesAndReplacedBuildingsOnGPU() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device is unavailable")
        }
        guard ModelTileMesh.isSupported(device: device) else {
            throw XCTSkip("This GPU has no ASTC textures")
        }

        let schema = ImmersiveMapSettings.day.mapStyle.schema
        let tri = [SIMD3<Float>(0, 0, 0), SIMD3<Float>(10, 0, 0), SIMD3<Float>(0, 20, 15)]
        var fixture = ModelTileFixture()
        fixture.models = [
            ModelTileFixture.Model(id: "photo_1", replaced: [(2, 1001, 15)], triangles: [tri]),
            ModelTileFixture.Model(id: "photo_2", replaced: [(2, 1002, 15)], triangles: [tri, tri]),
            ModelTileFixture.Model(id: "lmk_coit", replaced: [(2, 2001, 14), (2, 2001, 15)], triangles: [tri, tri]),
            ModelTileFixture.Model(id: "cc0_office", replaced: [(3, 3001, 15)], triangles: [tri]),
            ModelTileFixture.Model(id: "lmk_salesforce", replaced: [(3, 2002, 15)], triangles: [tri])
        ]
        let data = fixture.serialized()
        let contents = try ModelTileContents(decoding: data)
        let mesh = try await ModelTileMesh.make(contents: contents,
                                                data: data,
                                                fileURL: nil,
                                                device: device,
                                                schema: schema)

        // photo_1 (0..<3) + photo_2 (3..<9) -> 0..<9; cc0_office (15..<18)
        XCTAssertEqual(mesh.regularIndexRanges, [0..<9, 15..<18])
        // lmk_coit (9..<15); lmk_salesforce (18..<21)
        XCTAssertEqual(mesh.landmarkIndexRanges, [9..<15, 18..<21])
        XCTAssertEqual(mesh.indexCount, 21)

        let id1001 = try XCTUnwrap(schema.tileFeatureID(of: .way(1001)))
        let id1002 = try XCTUnwrap(schema.tileFeatureID(of: .way(1002)))
        let id2001 = try XCTUnwrap(schema.tileFeatureID(of: .way(2001)))
        let id2002 = try XCTUnwrap(schema.tileFeatureID(of: .relation(2002)))
        let id3001 = try XCTUnwrap(schema.tileFeatureID(of: .relation(3001)))

        XCTAssertEqual(mesh.replacedBuildingIDs[14], [id2001])
        XCTAssertEqual(mesh.replacedBuildingIDs[15], [id1001, id1002, id2001, id2002, id3001])
        XCTAssertEqual(mesh.landmarkReplacedBuildingIDs[14], [id2001])
        XCTAssertEqual(mesh.landmarkReplacedBuildingIDs[15], [id2001, id2002])
    }

    // MARK: - Landmark Horizon Tiles (>= 4,500 m View Distance at Coarsest LOD z14)

    func testLandmarkHorizonTilesGuarantee4500mCardinalReachWithZeroNearOverlap() {
        let cities: [(name: String, lat: Double, lon: Double)] = [
            ("Equator", 0.0, 0.0),
            ("San Francisco", 37.8, -122.4),
            ("New York City", 40.7, -74.0),
            ("London", 51.5, -0.1)
        ]
        let zooms: [Double] = [12.0, 13.0, 14.0, 15.0, 16.0]
        let minDistanceMeters = 4500.0
        let side = Double(1 << 14)

        for city in cities {
            let latRad = city.lat * (.pi / 180.0)
            let lonRad = city.lon * (.pi / 180.0)
            let centerNorm = ImmersiveMapProjection.worldMercator(latitude: latRad, longitude: lonRad)

            for zoom in zooms {
                let nearWanted: [Wanted]
                if zoom >= 14.0 {
                    let nearZoom = min(max(Int(zoom.rounded(.down)), 14), 16)
                    let centerNear = Tile.containing(normalizedWorld: centerNorm, zoom: nearZoom)
                    nearWanted = ModelTileRenderSubsystem.wantedTiles(
                        visibleTiles: [VisibleTile(x: centerNear.x, y: centerNear.y, z: nearZoom)],
                        zoom: nearZoom,
                        baseMapZoom: min(nearZoom, 15)
                    )
                } else {
                    nearWanted = []
                }

                let horizon = ModelTileRenderSubsystem.landmarkHorizonTiles(
                    centerLatitude: city.lat,
                    centerLongitude: city.lon,
                    worldWrap: 0,
                    nearWanted: nearWanted,
                    minDistanceMeters: minDistanceMeters
                )

                XCTAssertFalse(horizon.isEmpty, "\(city.name) z\(zoom) should produce horizon tiles")
                XCTAssertTrue(horizon.allSatisfy { $0.tile.z == 14 }, "\(city.name) z\(zoom) horizon must be z14")
                XCTAssertEqual(Set(horizon).count, horizon.count, "\(city.name) z\(zoom) horizon must be unique")

                // 1. Zero overlap against nearWanted.
                for h in horizon {
                    let overlapsNear = nearWanted.contains { near in
                        near.worldWrap == h.worldWrap && near.tile.sharesGround(with: h.tile)
                    }
                    XCTAssertFalse(overlapsNear, "\(city.name) z\(zoom): horizon tile \(h) overlaps nearWanted")
                }

                // 2. Combined coverage (nearWanted projected to z14 + horizon) must reach >= 4,500 m
                //    in all 4 cardinal directions from the exact center coordinate.
                var coveredZ14 = Set<Wanted>(horizon)
                for near in nearWanted {
                    if let parent = near.tile.findParentTile(atZoom: 14) {
                        coveredZ14.insert(Wanted(tile: parent, worldWrap: near.worldWrap))
                    }
                }

                let metersPerDegreeLat = 111_132.92
                let metersPerDegreeLon = 111_319.49 * cos(latRad)
                let dLat = minDistanceMeters / metersPerDegreeLat
                let dLon = minDistanceMeters / metersPerDegreeLon
                let cardinalTargets: [(String, Double, Double)] = [
                    ("North", city.lat + dLat, city.lon),
                    ("South", city.lat - dLat, city.lon),
                    ("East", city.lat, city.lon + dLon),
                    ("West", city.lat, city.lon - dLon)
                ]

                for (dir, targetLat, targetLon) in cardinalTargets {
                    let targetNorm = ImmersiveMapProjection.worldMercator(
                        latitude: targetLat * (.pi / 180.0),
                        longitude: targetLon * (.pi / 180.0)
                    )
                    let targetTile = Tile.containing(normalizedWorld: targetNorm, zoom: 14)
                    let expected = Wanted(tile: targetTile, worldWrap: 0)
                    XCTAssertTrue(coveredZ14.contains(expected),
                                  "\(city.name) z\(zoom): 4,500 m \(dir) point (\(targetLat), \(targetLon)) tile \(targetTile) missing from coverage")
                }

                // 3. Nearest-first ordering: Euclidean tile distance from center z14 tile is non-decreasing.
                let centerZ14 = Tile.containing(normalizedWorld: centerNorm, zoom: 14)
                var previousDistSq = -1
                for item in horizon {
                    let unwrappedX = item.tile.x + Int(item.worldWrap) * Int(side)
                    let dx = unwrappedX - centerZ14.x
                    let dy = item.tile.y - centerZ14.y
                    let distSq = dx * dx + dy * dy
                    XCTAssertGreaterThanOrEqual(distSq, previousDistSq,
                                                "\(city.name) z\(zoom): horizon tiles must be ordered nearest first")
                    previousDistSq = distSq
                }
            }
        }
    }

    func testLandmarkHorizonTilesWrapAcrossAntimeridianAndClampY() {
        let horizon = ModelTileRenderSubsystem.landmarkHorizonTiles(
            centerLatitude: 0.0,
            centerLongitude: -179.99,
            worldWrap: 0,
            nearWanted: [],
            minDistanceMeters: 4500.0
        )

        XCTAssertTrue(horizon.contains { $0.worldWrap == -1 && $0.tile.x == (1 << 14) - 1 })
        XCTAssertTrue(horizon.allSatisfy { $0.tile.y >= 0 && $0.tile.y < (1 << 14) })
    }

    // MARK: - Settings, Uniforms & Metal Shader Compilation

    func testModelArchiveSettingsLandmarkDefaultsAndLiveUpdate() {
        let day = ImmersiveMapSettings.day.modelArchive
        XCTAssertEqual(day.landmarkMinimumZoom, 12.0)
        XCTAssertEqual(day.landmarkViewDistanceMeters, 4500.0)

        // Backward-compatible 9-argument initializer keeps exact defaults.
        let legacyInit = ImmersiveMapSettings.ModelArchiveSettings(
            archiveURL: day.archiveURL,
            requestHeaders: day.requestHeaders,
            memoryBudgetInBytes: day.memoryBudgetInBytes,
            diskCacheSizeInBytes: day.diskCacheSizeInBytes,
            depthBias: day.depthBias,
            minimumZoom: day.minimumZoom,
            mediumDetailZoom: day.mediumDetailZoom,
            highDetailZoom: day.highDetailZoom,
            detailSwitchMargin: day.detailSwitchMargin
        )
        XCTAssertEqual(legacyInit.landmarkMinimumZoom, 12.0)
        XCTAssertEqual(legacyInit.landmarkViewDistanceMeters, 4500.0)

        var updated = day
        updated.landmarkMinimumZoom = 11.5
        updated.landmarkViewDistanceMeters = 6000.0
        XCTAssertEqual(day.withDrawing(of: updated), updated,
                       "Changing landmark view distance or min zoom must apply live without recreating ModelTileStore")
    }

    func testModelTileLightingUniformLayoutAndMetalPipelineCompilation() throws {
        XCTAssertEqual(MemoryLayout<ModelTileLightingUniform>.stride, 16)
        XCTAssertEqual(ModelTileLightingUniform.bufferIndex, 5)
        XCTAssertNotEqual(ModelTileLightingUniform.bufferIndex, 4, "Must not collide with Shadow buffer(4)")
        XCTAssertNotEqual(ModelTileLightingUniform.bufferIndex, GroundFogUniform.bufferIndex,
                          "Must not collide with GroundFog buffer(12)")

        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device is unavailable")
        }
        guard let library = try? device.makeDefaultLibrary(bundle: ImmersiveMapResourceBundle.bundle()) else {
            throw XCTSkip("Compiled Metal library is unavailable")
        }

        let pipeline = ModelTilePipeline(metalDevice: device,
                                         pixelFormat: .bgra8Unorm,
                                         library: library,
                                         sampleCount: 1)
        XCTAssertNotNil(pipeline.pipelineState)
        XCTAssertNotNil(pipeline.belowGroundClippedPipelineState)
        XCTAssertNotNil(pipeline.shadowPipelineState)
    }

    @MainActor
    func testEndureControllerExposesNightFactorForModelTiles() {
        let controller = ImmersiveMapEndureController()
        XCTAssertEqual(controller.currentNightFactor(), 0)

        var env = EndureEnvironmentSettings.default
        env.nightFactor = 0.85
        controller.setEnvironment(env)
        XCTAssertEqual(controller.currentNightFactor(), 0.85, accuracy: 1e-6)
    }
}
