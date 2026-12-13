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

    func testLandmarkArchiveURLBuilderAndWithDrawingBehavior() {
        let day = ImmersiveMapSettings.day
        XCTAssertNil(day.modelArchive.landmarkArchiveURL)

        let primaryURL = URL(string: "https://cdn.example.com/models.pmtiles")!
        let landmarkURL = URL(string: "https://cdn.example.com/landmarks.pmtiles")!

        let configured = day
            .modelArchive(primaryURL)
            .landmarkArchive(landmarkURL)
        XCTAssertEqual(configured.modelArchive.archiveURL, primaryURL)
        XCTAssertEqual(configured.modelArchive.landmarkArchiveURL, landmarkURL)

        // Setting modelArchive preserves landmarkArchiveURL regardless of chaining order.
        let reversed = day
            .landmarkArchive(landmarkURL)
            .modelArchive(primaryURL)
        XCTAssertEqual(reversed.modelArchive.archiveURL, primaryURL)
        XCTAssertEqual(reversed.modelArchive.landmarkArchiveURL, landmarkURL)

        // Clearing landmarkArchive sets it back to nil without affecting primary archiveURL.
        let cleared = configured.landmarkArchive(nil)
        XCTAssertEqual(cleared.modelArchive.archiveURL, primaryURL)
        XCTAssertNil(cleared.modelArchive.landmarkArchiveURL)

        // landmarkArchiveURL MUST stay out of withDrawing(of:) so changing it
        // triggers horizon store recreation in RenderPersistentContext.applySettings.
        let withoutLandmark = day.modelArchive(primaryURL).modelArchive
        let withLandmark = configured.modelArchive
        XCTAssertNotEqual(withoutLandmark.withDrawing(of: withLandmark), withLandmark,
                          "Changing landmarkArchiveURL must not be treated as a drawing-only change")
        XCTAssertNil(withoutLandmark.withDrawing(of: withLandmark).landmarkArchiveURL)
    }

    func testDualStoreRoutingLeavesPrimaryStoreUntouchedAtZ12AndZ13() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device is unavailable")
        }
        guard ModelTileMesh.isSupported(device: device) else {
            throw XCTSkip("This GPU has no ASTC textures")
        }
        guard let library = try? device.makeDefaultLibrary(bundle: ImmersiveMapResourceBundle.bundle()) else {
            throw XCTSkip("Compiled Metal library is unavailable")
        }

        let schema = ImmersiveMapSettings.day.mapStyle.schema
        let primaryRequested = Locked<[Tile]>([])
        let horizonRequested = Locked<[Tile]>([])

        let primaryStore = ModelTileStore(device: device,
                                          schema: schema,
                                          costLimitBytes: 1 << 20,
                                          loadTile: { tile in
                                              primaryRequested.withLock { $0.append(tile) }
                                              return .missing
                                          })
        let horizonStore = ModelTileStore(device: device,
                                          schema: schema,
                                          costLimitBytes: 1 << 20,
                                          loadTile: { tile in
                                              horizonRequested.withLock { $0.append(tile) }
                                              return .missing
                                          })

        let pipeline = ModelTilePipeline(metalDevice: device,
                                         pixelFormat: .bgra8Unorm,
                                         library: library,
                                         sampleCount: 1)
        let depthState = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestShadowFallback")

        let subsystem = ModelTileRenderSubsystem(store: primaryStore,
                                                 horizonStore: horizonStore,
                                                 pipeline: pipeline,
                                                 extrudedDepthState: depthState,
                                                 surfaceMaskState: depthState,
                                                 depthDisabledState: depthState,
                                                 shadowMapTextureProvider: { nil },
                                                 shadowFallbackTexture: shadowFallback,
                                                 riseSeconds: 0)

        func makeFrameContext(zoom: Double, visibleTiles: [VisibleTile], tileZoomLevel: Int) -> (FrameContext, FrameDiagnostics) {
            let lat = 37.7749
            let lon = -122.4194
            let norm = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0,
                                                            longitude: lon * .pi / 180.0)
            let cameraState = ImmersiveMapCameraState(centerWorldMercator: norm, zoom: zoom, bearing: 0, pitch: 0)
            let renderMapSize = pow(2.0, zoom) * 512.0
            let flatPan = SIMD2<Double>(1.0 - 2.0 * norm.x, 1.0 - 2.0 * norm.y)
            let flatState = FlatRenderState(pan: flatPan, renderMapSize: renderMapSize)
            let presentation = ResolvedPresentationState(
                semanticWorldState: SemanticWorldState(cameraState: cameraState),
                presentationState: ImmersiveMapPresentationState(transition: 1.0),
                renderNormalizationState: RenderNormalizationState(zoomScale: pow(2.0, zoom),
                                                                   globeRenderRadius: 1.0,
                                                                   flatRenderMapSize: renderMapSize),
                renderSurfaceMode: .flat,
                screenSpaceProjectionMode: .flat,
                globeRenderState: GlobeRenderState(pan: norm,
                                                   renderRadius: 1.0,
                                                   globeUniform: GlobeUniform(panX: 0, panY: 0, radius: 1, transition: 1)),
                flatRenderState: flatState
            )
            // Wide orthographic projection so every candidate around the camera is frustum-visible.
            let widePV = Matrix.scaleMatrix(sx: 1e-6, sy: 1e-6, sz: 1e-6)
            let matrices = FrameCameraMatrices(projectionView: widePV,
                                               view: matrix_identity_float4x4,
                                               screen: matrix_identity_float4x4)
            let diagnostics = FrameDiagnostics(frameIndex: 1, frameDeltaTime: 1.0 / 60.0)
            let settings = ImmersiveMapSettings.day
            let services = FrameContextServices(diagnostics: diagnostics,
                                                settings: settings,
                                                baseColors: FrameBaseColors(settings.mapStyle.baseColors, atZoom: zoom),
                                                now: Date())
            let centerTile = Tile.containing(normalizedWorld: norm, zoom: max(tileZoomLevel, 0))
            let visible = VisibleContentState(centerWorldMercator: norm,
                                              center: Center(tileX: Double(centerTile.x), tileY: Double(centerTile.y)),
                                              visibleTiles: visibleTiles,
                                              tileZoomLevel: tileZoomLevel,
                                              coverageVersion: 1)
            let ctx = FrameContext(frameIndex: 1,
                                   time: 1.0,
                                   deltaTime: 1.0 / 60.0,
                                   drawSize: CGSize(width: 800, height: 600),
                                   viewport: SIMD2<Float>(800, 600),
                                   cameraMatrices: matrices,
                                   cameraEye: SIMD3<Float>(0, 0, 1000),
                                   commandBuffer: nil,
                                   services: services,
                                   planningZoom: zoom,
                                   resolvedPresentation: presentation,
                                   visibleContent: visible,
                                   diagnostics: diagnostics)
            return (ctx, diagnostics)
        }

        // At z12 and z13 (below minimumZoom 14), primaryStore must receive ZERO fetches,
        // while horizonStore receives the z14 horizon tiles.
        for zoom in [12.0, 13.0] {
            let (ctx, diagnostics) = makeFrameContext(zoom: zoom, visibleTiles: [], tileZoomLevel: Int(zoom))
            subsystem.update(frameContext: ctx)
            XCTAssertGreaterThan(diagnostics.counters[.modelTiles] ?? 0, 0,
                                 "z\(zoom) should request horizon z14 tiles")
        }

        // Allow detached load tasks to fire.
        let deadline = Date().addingTimeInterval(5)
        while horizonRequested.withLock({ $0.isEmpty }) && Date() < deadline {
            try await Task.sleep(nanoseconds: 5_000_000)
        }

        XCTAssertTrue(primaryRequested.withLock { $0.isEmpty },
                      "Primary store must receive zero tile fetches at z12/z13 when horizonStore is active")
        let horizonAtLowZoom = horizonRequested.withLock { $0 }
        XCTAssertFalse(horizonAtLowZoom.isEmpty,
                       "Horizon store must receive z14 landmark tiles at z12/z13")
        XCTAssertTrue(horizonAtLowZoom.allSatisfy { $0.z == ModelTileDetail.low.tileZoom },
                      "Horizon store must only receive coarsest-LOD z14 tiles")

        // At z14 (near-field active), nearWanted goes ONLY to primaryStore and horizon goes ONLY to horizonStore.
        let normSF = ImmersiveMapProjection.worldMercator(latitude: 37.7749 * .pi / 180.0,
                                                          longitude: -122.4194 * .pi / 180.0)
        let centerZ14 = Tile.containing(normalizedWorld: normSF, zoom: 14)
        let visibleZ14 = [VisibleTile(x: centerZ14.x, y: centerZ14.y, z: 14)]
        let (ctxZ14, diagZ14) = makeFrameContext(zoom: 14.5, visibleTiles: visibleZ14, tileZoomLevel: 14)
        subsystem.update(frameContext: ctxZ14)

        let z14Deadline = Date().addingTimeInterval(5)
        while primaryRequested.withLock({ $0.isEmpty }) && Date() < z14Deadline {
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        let primaryAtZ14 = Set(primaryRequested.withLock { $0 })
        XCTAssertFalse(primaryAtZ14.isEmpty, "Primary store must fetch near tiles at z14.5")
        XCTAssertTrue(primaryAtZ14.contains(centerZ14), "Primary store should include the visible center z14 tile")
        XCTAssertGreaterThan(diagZ14.counters[.modelTiles] ?? 0, primaryAtZ14.count,
                             "Diagnostics modelTiles counter should sum near and horizon counts")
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
