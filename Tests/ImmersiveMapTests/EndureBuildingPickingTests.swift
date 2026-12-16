// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
@testable import ImmersiveMap
import Metal
import ModelTileFormat
import ModelTileFormatTestSupport
import PMTiles
import simd
import XCTest

final class EndureBuildingPickingTests: XCTestCase {
    // MARK: - 1. Kit Building Span Ray-Pick with Terrain Relief Lift + Zoom/Distance Culling

    func testKitBuildingSpanPickWithTerrainReliefLiftAndZoomDistanceCulling() throws {
        let lat = 37.3861
        let lng = -122.0839
        let renderMapSize = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: lat * .pi / 180.0, renderMapSize: renderMapSize))

        let kitTileKey = "15/5270/12708"
        let kitSpan = EndureBuildingPickSpan(
            osmId: 777_001,
            seed: 0.37,
            minMeters: SIMD3<Float>(-15, 0, -15),
            maxMeters: SIMD3<Float>(15, 25, 15)
        )
        let kitInst = EndureKitTileInstance(
            zUpMatrix: matrix_identity_float4x4,
            flags: 0,
            seed: 0.37
        )
        let kitPayload = EndureKitTilePayload(
            tileKey: kitTileKey,
            tileLat: lat,
            tileLng: lng,
            instances: [kitInst],
            ranges: [EndureKitTileRange(moduleKey: "pack/mod_0", firstInstance: 0, instanceCount: 1)],
            buildingPickSpans: [kitSpan],
            revision: 1
        )

        func makeSideCameraFrameState(eyeZMetres: Float,
                                      eyeOffsetSouthMetres: Float = 120.0,
                                      planningZoom: Double = 16.0,
                                      kitLifts: [String: [Float]] = [kitTileKey: [150.0]],
                                      activeKeys: Set<String>? = nil) -> EndurePickFrameState {
            let eye = SIMD3<Float>(0, -eyeOffsetSouthMetres * upm, eyeZMetres * upm)
            let center = SIMD3<Float>(0, 0, eyeZMetres * upm)
            let view = Matrix.lookAt(eye: eye, center: center, up: SIMD3<Float>(0, 0, 1))
            let proj = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 1500 * upm)
            let pv = proj * view
            return EndurePickFrameState(
                projectionView: pv,
                inverseProjectionView: pv.inverse,
                cameraEyeWorld: eye,
                flatRenderPan: flatPan,
                renderMapSize: renderMapSize,
                isFlatMode: true,
                planningZoom: planningZoom,
                reliefDatumMetres: 0,
                reliefStrength: 1.0,
                reliefUnitsPerMetre: upm,
                kitLiftsByTile: kitLifts,
                activeKitTileKeys: activeKeys
            )
        }

        let centerPt = CGPoint(x: 50, y: 50)
        let viewport = CGSize(width: 100, height: 100)

        // A) Ray at lifted height z = 162 m (span is lifted to 150..175 m) MUST hit the kit building.
        let liftedHit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: makeSideCameraFrameState(eyeZMetres: 162.0),
            instancedBatches: [:],
            buildingTiles: [:],
            kitTiles: [kitTileKey: kitPayload],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(tileKey, osmId, seed, _, _, distM, modelId, landmarkSlug) = liftedHit {
            XCTAssertEqual(tileKey, kitTileKey)
            XCTAssertEqual(osmId, 777_001)
            XCTAssertEqual(seed, 0.37, accuracy: 1e-5)
            XCTAssertGreaterThan(distM, 0)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected lifted kit building hit at z=162m, got \(String(describing: liftedHit))")
        }

        // B) Ray at unlifted height z = 12 m MUST MISS the lifted kit building (not stuck at z = 0).
        let unliftedRay = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: makeSideCameraFrameState(eyeZMetres: 12.0),
            instancedBatches: [:],
            buildingTiles: [:],
            kitTiles: [kitTileKey: kitPayload],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case .proceduralBuilding = unliftedRay {
            XCTFail("Lifted kit building must NOT be hit at unlifted z=12m, got \(String(describing: unliftedRay))")
        }

        // C) Below KIT_MINIMUM_ZOOM (14.5), kit spans MUST be skipped.
        let lowZoomHit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: makeSideCameraFrameState(eyeZMetres: 162.0, planningZoom: 14.2),
            instancedBatches: [:],
            buildingTiles: [:],
            kitTiles: [kitTileKey: kitPayload],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case .proceduralBuilding = lowZoomHit {
            XCTFail("Kit building must be skipped below KIT_MINIMUM_ZOOM=14.5, got \(String(describing: lowZoomHit))")
        }

        // D) Beyond KIT_MAX_DRAW_DISTANCE_METRES (600 m), kit spans MUST be skipped.
        let farHit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: makeSideCameraFrameState(eyeZMetres: 162.0, eyeOffsetSouthMetres: 700.0),
            instancedBatches: [:],
            buildingTiles: [:],
            kitTiles: [kitTileKey: kitPayload],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case .proceduralBuilding = farHit {
            XCTFail("Kit building beyond 600 m must be skipped, got \(String(describing: farHit))")
        }
    }

    // MARK: - 2. Model-Archive & Landmark Picking (Real baked_gherkin_z14.immt.gz + photo_osm_way_836474103)

    func testModelTilePickRealBakedGherkinAndPhotoOsmModel() async throws {
        // Load & decode real Rust-baked baked_gherkin_z14.immt.gz fixture.
        let fixtureURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // ImmersiveMapTests
            .deletingLastPathComponent() // Tests
            .appendingPathComponent("ModelTileFormatTests/Fixtures/baked_gherkin_z14.immt.gz")
        let compressed = try Data(contentsOf: fixtureURL)
        let raw = try PMTilesGzip.decompress(compressed, compression: .gzip)
        let gherkinContents = try ModelTileContents(decoding: raw)

        XCTAssertEqual([gherkinContents.zoom, gherkinContents.x, gherkinContents.y], [14, 8188, 5447])
        let gherkinRawModel = try XCTUnwrap(gherkinContents.models.first)
        XCTAssertEqual(gherkinRawModel.id, "lmk_polygonia_gherkin_tower")
        XCTAssertEqual(gherkinRawModel.latitude, 51.5145, accuracy: 0.01)
        XCTAssertEqual(gherkinRawModel.longitude, -0.0803, accuracy: 0.01)

        // Verify ModelTileMesh.pickableModels retains latitude, longitude, altitudeMeters, and primaryOsmId.
        let pickableFromContents: [ModelTilePickableModel]
        if let device = MTLCreateSystemDefaultDevice(), ModelTileMesh.isSupported(device: device) {
            let schema = ImmersiveMapSettings.day.mapStyle.schema
            let mesh = try await ModelTileMesh.make(
                contents: gherkinContents,
                data: raw,
                fileURL: nil,
                device: device,
                schema: schema
            )
            pickableFromContents = mesh.pickableModels
        } else {
            pickableFromContents = ModelTileMesh.makePickableModels(from: gherkinContents.models)
        }

        let gherkinPickable = try XCTUnwrap(pickableFromContents.first)
        XCTAssertEqual(gherkinPickable.id, "lmk_polygonia_gherkin_tower")
        XCTAssertTrue(gherkinPickable.isLandmark)
        XCTAssertEqual(gherkinPickable.primaryOsmId, 4_959_489)
        XCTAssertEqual(gherkinPickable.latitude, gherkinRawModel.latitude, accuracy: 1e-6)
        XCTAssertEqual(gherkinPickable.longitude, gherkinRawModel.longitude, accuracy: 1e-6)
        XCTAssertEqual(gherkinPickable.altitudeMeters, gherkinRawModel.altitudeMeters, accuracy: 1e-5)

        // Verify primaryOsmId fallback parsing across photo_osm_{way|relation|node}_(\d+) and z15 priority.
        XCTAssertEqual(ModelTileMesh.parsePhotoOsmId(from: "photo_osm_way_836474103"), 836_474_103)
        XCTAssertEqual(ModelTileMesh.parsePhotoOsmId(from: "photo_osm_relation_123456"), 123_456)
        XCTAssertEqual(ModelTileMesh.parsePhotoOsmId(from: "photo_osm_node_42"), 42)
        XCTAssertNil(ModelTileMesh.parsePhotoOsmId(from: "lmk_polygonia_gherkin_tower"))
        XCTAssertNil(ModelTileMesh.parsePhotoOsmId(from: "photo_osm_way_notanumber"))

        let z14AndZ15Model = ModelTileContents.Model(
            id: "photo_osm_way_999",
            latitude: 51.5,
            longitude: -0.08,
            altitudeMeters: 0,
            replacedBuildings: [
                .init(element: .way(111), mapTileZoom: 14),
                .init(element: .relation(222), mapTileZoom: 15),
            ],
            firstIndex: 0,
            indexCount: 3,
            boundsMinimum: .zero,
            boundsMaximum: .one
        )
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: z14AndZ15Model), 222, "z15 replacedBuilding must take priority")

        let onlyZ14Model = ModelTileContents.Model(
            id: "photo_osm_way_999",
            replacedBuildings: [.init(element: .way(111), mapTileZoom: 14)],
            firstIndex: 0,
            indexCount: 3,
            boundsMinimum: .zero,
            boundsMaximum: .one
        )
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: onlyZ14Model), 111, "any-zoom replacedBuilding beats photo id parse")

        let photoModel = ModelTileContents.Model(
            id: "photo_osm_way_836474103",
            latitude: 51.5150,
            longitude: -0.0810,
            altitudeMeters: 0,
            replacedBuildings: [],
            firstIndex: 0,
            indexCount: 6,
            boundsMinimum: SIMD3<Float>(1800, 1800, 0),
            boundsMaximum: SIMD3<Float>(1950, 1950, 120)
        )
        let photoPickable = try XCTUnwrap(ModelTileMesh.makePickableModels(from: [photoModel]).first)
        XCTAssertEqual(photoPickable.primaryOsmId, 836_474_103)
        XCTAssertFalse(photoPickable.isLandmark)

        // Build tile-to-world matrix using ModelTileRenderSubsystem.placement (exact engine math) + terrain lift.
        let renderMapSize = 512.0 * pow(2.0, 15.0)
        let merc = ImmersiveMapProjection.worldMercator(
            latitude: gherkinPickable.latitude * .pi / 180.0,
            longitude: gherkinPickable.longitude * .pi / 180.0
        )
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let flatState = FlatRenderState(pan: flatPan, renderMapSize: renderMapSize)
        let gherkinTile = gherkinContents.tile
        let placement = ModelTileRenderSubsystem.placement(of: gherkinTile, worldWrap: 0, flatRenderState: flatState)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(
            latitudeRadians: gherkinPickable.latitude * .pi / 180.0,
            renderMapSize: renderMapSize
        ))
        let liftWorldZ = 45.0 * upm
        var tileToWorld = placement.modelMatrix
        tileToWorld.columns.3.z += liftWorldZ

        let drawnTile = DrawnArchiveModelTile(
            tileKey: "\(gherkinTile.z)/\(gherkinTile.x)/\(gherkinTile.y)",
            modelMatrix: tileToWorld,
            inverseModelMatrix: simd_inverse(tileToWorld),
            landmarksOnly: false,
            pickableModels: [gherkinPickable, photoPickable]
        )

        let viewport = CGSize(width: 400, height: 400)

        // 1) Fire a ray at the Gherkin's lifted world center -> hits lmk_polygonia_gherkin_tower.
        let gherkinTileCenter = (gherkinPickable.boundsMin + gherkinPickable.boundsMax) * 0.5
        let gherkinWorldCenter = (tileToWorld * SIMD4<Float>(gherkinTileCenter, 1.0)).xyz
        let gherkinEye = gherkinWorldCenter + SIMD3<Float>(0, -250 * upm, 120 * upm)
        let gherkinView = Matrix.lookAt(eye: gherkinEye, center: gherkinWorldCenter, up: SIMD3<Float>(0, 0, 1))
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.7, aspect: 1.0, near: 1 * upm, far: 5000 * upm)
        let gherkinPV = proj * gherkinView

        let gherkinFrameState = EndurePickFrameState(
            projectionView: gherkinPV,
            inverseProjectionView: gherkinPV.inverse,
            cameraEyeWorld: gherkinEye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 15.0,
            reliefDatumMetres: 0,
            reliefStrength: 1.0,
            reliefUnitsPerMetre: upm,
            drawnArchiveModelTiles: [drawnTile]
        )

        let gherkinHit = EndurePickMath.pick(
            viewPoint: CGPoint(x: 200, y: 200),
            viewportSize: viewport,
            frameState: gherkinFrameState,
            instancedBatches: [:],
            buildingTiles: [:],
            kitTiles: [:],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(tileKey, osmId, seed, hitLat, hitLng, distM, modelId, landmarkSlug) = gherkinHit {
            XCTAssertEqual(tileKey, "14/8188/5447")
            XCTAssertEqual(osmId, 4_959_489)
            XCTAssertEqual(seed, 0)
            XCTAssertEqual(hitLat, gherkinPickable.latitude, accuracy: 1e-6)
            XCTAssertEqual(hitLng, gherkinPickable.longitude, accuracy: 1e-6)
            XCTAssertGreaterThan(distM, 0)
            XCTAssertEqual(modelId, "lmk_polygonia_gherkin_tower")
            XCTAssertEqual(landmarkSlug, "lmk_polygonia_gherkin_tower")
        } else {
            XCTFail("Expected Gherkin archive landmark hit, got \(String(describing: gherkinHit))")
        }

        // 2) Fire a ray at the photo_osm_way_836474103 model's lifted center -> osmId 836474103, landmarkSlug == nil.
        let photoTileCenter = (photoPickable.boundsMin + photoPickable.boundsMax) * 0.5
        let photoWorldCenter = (tileToWorld * SIMD4<Float>(photoTileCenter, 1.0)).xyz
        let photoEye = photoWorldCenter + SIMD3<Float>(0, -180 * upm, 80 * upm)
        let photoPV = proj * Matrix.lookAt(eye: photoEye, center: photoWorldCenter, up: SIMD3<Float>(0, 0, 1))
        let photoFrameState = EndurePickFrameState(
            projectionView: photoPV,
            inverseProjectionView: photoPV.inverse,
            cameraEyeWorld: photoEye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 15.0,
            reliefDatumMetres: 0,
            reliefStrength: 1.0,
            reliefUnitsPerMetre: upm,
            drawnArchiveModelTiles: [drawnTile]
        )

        let photoHit = EndurePickMath.pick(
            viewPoint: CGPoint(x: 200, y: 200),
            viewportSize: viewport,
            frameState: photoFrameState,
            instancedBatches: [:],
            buildingTiles: [:],
            kitTiles: [:],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(tileKey, osmId, seed, hitLat, hitLng, distM, modelId, landmarkSlug) = photoHit {
            XCTAssertEqual(tileKey, "14/8188/5447")
            XCTAssertEqual(osmId, 836_474_103)
            XCTAssertEqual(seed, 0)
            XCTAssertEqual(hitLat, 51.5150, accuracy: 1e-6)
            XCTAssertEqual(hitLng, -0.0810, accuracy: 1e-6)
            XCTAssertGreaterThan(distM, 0)
            XCTAssertEqual(modelId, "photo_osm_way_836474103")
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected photo_osm_way_836474103 hit, got \(String(describing: photoHit))")
        }
    }

    // MARK: - 3. Nearest-Hit Competition (Kit vs Archive vs Procedural) + landmarksOnly Filtering

    func testNearestHitCompetitionAcrossKitArchiveAndProceduralPlusLandmarksOnly() {
        let lat = 51.5145
        let lng = -0.0803
        let renderMapSize = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: lat * .pi / 180.0, renderMapSize: renderMapSize))

        // Camera at y = -200m looking north (+Y) along z = 15m through 3 collinear buildings.
        let eye = SIMD3<Float>(0, -200 * upm, 15 * upm)
        let center = SIMD3<Float>(0, 0, 15 * upm)
        let view = Matrix.lookAt(eye: eye, center: center, up: SIMD3<Float>(0, 0, 1))
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 1000 * upm)
        let pv = proj * view

        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: lat * .pi / 180.0,
            longitude: lng * .pi / 180.0,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )
        // Archive model matrix mapping local metres directly into flat world (+X east, +Y north, +Z up).
        let archiveModelMatrix = simd_float4x4(columns: (
            SIMD4<Float>(upm, 0, 0, 0),
            SIMD4<Float>(0, upm, 0, 0),
            SIMD4<Float>(0, 0, upm, 0),
            SIMD4<Float>(originXY.x, originXY.y, 0, 1)
        ))
        let archiveInvMatrix = simd_inverse(archiveModelMatrix)

        func makeKitTile(northOffsetM: Float) -> [String: EndureKitTilePayload] {
            let span = EndureBuildingPickSpan(
                osmId: 1001,
                seed: 0.11,
                minMeters: SIMD3<Float>(-10, 0, northOffsetM - 10),
                maxMeters: SIMD3<Float>(10, 40, northOffsetM + 10)
            )
            return [
                "15/16376/10894": EndureKitTilePayload(
                    tileKey: "15/16376/10894",
                    tileLat: lat,
                    tileLng: lng,
                    instances: [EndureKitTileInstance(zUpMatrix: matrix_identity_float4x4, flags: 0, seed: 0.11)],
                    ranges: [EndureKitTileRange(moduleKey: "m", firstInstance: 0, instanceCount: 1)],
                    buildingPickSpans: [span],
                    revision: 1
                )
            ]
        }

        func makeProcTile(northOffsetM: Float) -> [String: EndureProceduralBuildingTilePayload] {
            let span = EndureBuildingPickSpan(
                osmId: 3003,
                seed: 0.33,
                minMeters: SIMD3<Float>(-10, 0, northOffsetM - 10),
                maxMeters: SIMD3<Float>(10, 40, northOffsetM + 10)
            )
            return [
                "15/16376/10894": EndureProceduralBuildingTilePayload(
                    key: "15/16376/10894",
                    tile: Tile(x: 16376, y: 10894, z: 15),
                    tileLat: lat,
                    tileLng: lng,
                    vertices: Data(),
                    opaqueIndices: Data(),
                    contactIndices: Data(),
                    buildingPickSpans: [span],
                    revision: 1
                )
            ]
        }

        func makeArchiveTile(northOffsetM: Float, isLandmark: Bool, landmarksOnly: Bool) -> [DrawnArchiveModelTile] {
            let id = isLandmark ? "lmk_polygonia_gherkin_tower" : "photo_osm_way_836474103"
            let model = ModelTilePickableModel(
                id: id,
                isLandmark: isLandmark,
                latitude: lat,
                longitude: lng,
                altitudeMeters: 0,
                boundsMin: SIMD3<Float>(-10, northOffsetM - 10, 0),
                boundsMax: SIMD3<Float>(10, northOffsetM + 10, 40),
                primaryOsmId: isLandmark ? 4_959_489 : 836_474_103
            )
            return [
                DrawnArchiveModelTile(
                    tileKey: "14/8188/5447",
                    modelMatrix: archiveModelMatrix,
                    inverseModelMatrix: archiveInvMatrix,
                    landmarksOnly: landmarksOnly,
                    pickableModels: [model]
                )
            ]
        }

        let centerPt = CGPoint(x: 50, y: 50)
        let viewport = CGSize(width: 100, height: 100)

        func runPick(kitY: Float, archiveY: Float, procY: Float, isLandmark: Bool, landmarksOnly: Bool) -> EndurePickResult? {
            let frameState = EndurePickFrameState(
                projectionView: pv,
                inverseProjectionView: pv.inverse,
                cameraEyeWorld: eye,
                flatRenderPan: flatPan,
                renderMapSize: renderMapSize,
                isFlatMode: true,
                planningZoom: 16.0,
                reliefDatumMetres: 0,
                reliefStrength: 0,
                reliefUnitsPerMetre: 0,
                drawnArchiveModelTiles: makeArchiveTile(northOffsetM: archiveY, isLandmark: isLandmark, landmarksOnly: landmarksOnly)
            )
            return EndurePickMath.pick(
                viewPoint: centerPt,
                viewportSize: viewport,
                frameState: frameState,
                instancedBatches: [:],
                buildingTiles: makeProcTile(northOffsetM: procY),
                kitTiles: makeKitTile(northOffsetM: kitY),
                waterTiles: [:],
                elevationSampler: nil,
                sceneModelHitTester: nil
            )
        }

        // Case 1: Kit is closest (y = -50m -> 150m from eye) vs Archive (0m) vs Procedural (+50m).
        if case let .proceduralBuilding(_, osmId, seed, _, _, _, modelId, landmarkSlug) =
            runPick(kitY: -50, archiveY: 0, procY: 50, isLandmark: true, landmarksOnly: false) {
            XCTAssertEqual(osmId, 1001)
            XCTAssertEqual(seed, 0.11, accuracy: 1e-5)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected kit building to win when nearest")
        }

        // Case 2: Archive landmark is closest (y = -50m) vs Kit (0m) vs Procedural (+50m).
        if case let .proceduralBuilding(_, osmId, seed, _, _, _, modelId, landmarkSlug) =
            runPick(kitY: 0, archiveY: -50, procY: 50, isLandmark: true, landmarksOnly: false) {
            XCTAssertEqual(osmId, 4_959_489)
            XCTAssertEqual(seed, 0)
            XCTAssertEqual(modelId, "lmk_polygonia_gherkin_tower")
            XCTAssertEqual(landmarkSlug, "lmk_polygonia_gherkin_tower")
        } else {
            XCTFail("Expected archive landmark to win when nearest")
        }

        // Case 3: Procedural is closest (y = -50m) vs Kit (0m) vs Archive (+50m).
        if case let .proceduralBuilding(_, osmId, seed, _, _, _, modelId, landmarkSlug) =
            runPick(kitY: 0, archiveY: 50, procY: -50, isLandmark: true, landmarksOnly: false) {
            XCTAssertEqual(osmId, 3003)
            XCTAssertEqual(seed, 0.33, accuracy: 1e-5)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected procedural building to win when nearest")
        }

        // Case 4: landmarksOnly == true MUST skip non-landmark photo model even when it is closest!
        if case let .proceduralBuilding(_, osmId, _, _, _, _, modelId, landmarkSlug) =
            runPick(kitY: 0, archiveY: -50, procY: 50, isLandmark: false, landmarksOnly: true) {
            XCTAssertEqual(osmId, 1001, "Non-landmark archive model must be ignored in landmarksOnly mode; kit behind it must win")
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected kit building behind skipped non-landmark model to win")
        }

        // Case 5: landmarksOnly == true STILL hits a landmark model when it is closest!
        if case let .proceduralBuilding(_, osmId, _, _, _, _, modelId, landmarkSlug) =
            runPick(kitY: 0, archiveY: -50, procY: 50, isLandmark: true, landmarksOnly: true) {
            XCTAssertEqual(osmId, 4_959_489)
            XCTAssertEqual(modelId, "lmk_polygonia_gherkin_tower")
            XCTAssertEqual(landmarkSlug, "lmk_polygonia_gherkin_tower")
        } else {
            XCTFail("Expected landmark model to remain pickable in landmarksOnly mode")
        }
    }

    // MARK: - 4. Metal Shader Compilation & Kit Highlight Parity Test (EndureKitTiles.metal)

    func testEndureKitTilesMetalShaderCompilesAndHighlightsMatchingSeed() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Verify EndureKitTiles.metal compiled cleanly with all 3 entry points.
        let names = Set(library.functionNames)
        XCTAssertTrue(names.contains("endureKitTileShadowVertex"))
        XCTAssertTrue(names.contains("endureKitTileVertex"))
        XCTAssertTrue(names.contains("endureKitTileFragment"))

        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)

        // Single quad mesh rendered twice: left instance has matching highlightSeed (0.37), right does not (0.81).
        let verts: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-3, -3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 3, -3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 3,  3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>(-3,  3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        let packed = try XCTUnwrap(EndureKitModuleBufferLayout.makeBuffer(
            device: device, label: "TestKitHighlightMod", vertices: verts, stdIndices: indices, nightIndices: []
        ))

        var leftMat = matrix_identity_float4x4
        leftMat.columns.3 = SIMD4<Float>(-5, 0, 0, 1)
        var rightMat = matrix_identity_float4x4
        rightMat.columns.3 = SIMD4<Float>(5, 0, 0, 1)
        let instances = [
            EndureKitTileInstance(zUpMatrix: leftMat, flags: 0, seed: 0.37),
            EndureKitTileInstance(zUpMatrix: rightMat, flags: 0, seed: 0.81),
        ]
        let instBuf = try XCTUnwrap(device.makeBuffer(
            bytes: instances,
            length: instances.count * MemoryLayout<EndureKitTileInstance>.stride,
            options: .storageModeShared
        ))

        // Neutral warm gray palette so blue highlight tint stands out clearly.
        let paletteTex = try XCTUnwrap(EndureSharedResources.makeSRGBRGBA8Texture(
            device: device, data: Data([180, 160, 140, 255]), width: 1, height: 1, label: "TestNeutralKitPal"
        ))
        let shadowFallback = FallbackDepthTexture.make(
            device: device,
            pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
            arrayLength: ShadowCascadeAtlas.sliceCount,
            label: "TestHighlightShadowFallback"
        )

        let width = 64
        let height = 64
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .mapDepthStencil, width: width, height: height, mipmapped: false)
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(0.1, 0, 0, 0),
            SIMD4<Float>(0, 0.1, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(0, 0, 0.5, 1)
        ))
        var camera = CameraUniform(matrix: ortho, eye: SIMD3<Float>(0, 0, 10), padding: 0)
        var tileUniform = EndureKitTileUniform(model: matrix_identity_float4x4, originAndScale: SIMD4<Float>(0, 0, 0, 1))
        var disabledRelief = EndureKitReliefUniforms.disabled
        var env = EndureEnvironmentSettings.default.makeUniforms(frameTimeSeconds: 0, highlightSeedOverride: 0.37)
        var shadowUniform = ShadowUniform.disabled
        var groundFogUniform = GroundFogUniform.disabled

        let cmdBuf = try XCTUnwrap(queue.makeCommandBuffer())
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colorTex
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.depthAttachment.texture = depthTex
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1.0
        pass.stencilAttachment.texture = depthTex
        pass.stencilAttachment.loadAction = .clear
        pass.stencilAttachment.storeAction = .dontCare
        pass.stencilAttachment.clearStencil = 0

        let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: pass))
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        enc.setRenderPipelineState(resources.kitTilePipeline)
        enc.setVertexBuffer(packed.buffer, offset: packed.layout.vertexOffset, index: 0)
        enc.setVertexBytes(&camera, length: MemoryLayout<CameraUniform>.stride, index: 1)
        enc.setVertexBytes(&tileUniform, length: MemoryLayout<EndureKitTileUniform>.stride, index: 2)
        enc.setVertexBuffer(instBuf, offset: 0, index: 3)
        enc.setVertexBytes(&disabledRelief, length: MemoryLayout<EndureKitReliefUniforms>.stride, index: 4)
        enc.setVertexTexture(resources.fallbackReliefTexture, index: 0)
        enc.setVertexSamplerState(resources.reliefSampler, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 0)
        enc.setFragmentBytes(&shadowUniform, length: MemoryLayout<ShadowUniform>.stride, index: 2)
        enc.setFragmentBytes(&groundFogUniform, length: MemoryLayout<GroundFogUniform>.stride, index: 12)
        enc.setFragmentTexture(paletteTex, index: 0)
        enc.setFragmentTexture(shadowFallback, index: 1)
        enc.drawIndexedPrimitives(type: .triangle,
                                  indexCount: packed.layout.stdIndexCount,
                                  indexType: .uint32,
                                  indexBuffer: packed.buffer,
                                  indexBufferOffset: packed.layout.stdIndexOffset,
                                  instanceCount: 2)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)

        // BGRA pixel at left quad center (x = 16, y = 32) vs right quad center (x = 48, y = 32).
        let leftIdx = (32 * width + 16) * 4
        let rightIdx = (32 * width + 48) * 4
        let leftB = Int(pixels[leftIdx])
        let leftR = Int(pixels[leftIdx + 2])
        let rightB = Int(pixels[rightIdx])
        let rightR = Int(pixels[rightIdx + 2])

        XCTAssertGreaterThan(leftB, leftR + 30, "Highlighted kit building (seed=0.37) must be strongly blue-tinted (B=\(leftB), R=\(leftR))")
        XCTAssertGreaterThan(leftB, rightB + 30, "Highlighted kit building must have higher blue channel than unhighlighted (leftB=\(leftB), rightB=\(rightB))")
        XCTAssertGreaterThanOrEqual(rightR, rightB, "Unhighlighted warm-gray kit building must stay warm (R=\(rightR), B=\(rightB))")
    }

    // MARK: - 5. Scripted Pick Proof Table (5 Kit Buildings + 3 Archive/Landmark Models)

    @MainActor
    func testScriptedPickProofTable5KitAnd3ArchiveModels() throws {
        // Decode real baked_gherkin_z14.immt.gz for archive model #1.
        let fixtureURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("ModelTileFormatTests/Fixtures/baked_gherkin_z14.immt.gz")
        let compressed = try Data(contentsOf: fixtureURL)
        let raw = try PMTilesGzip.decompress(compressed, compression: .gzip)
        let gherkinContents = try ModelTileContents(decoding: raw)
        let gherkinPickable = try XCTUnwrap(ModelTileMesh.makePickableModels(from: gherkinContents.models).first)

        let baseLat = gherkinPickable.latitude
        let baseLng = gherkinPickable.longitude
        let renderMapSize = 512.0 * pow(2.0, 15.0)
        let merc = ImmersiveMapProjection.worldMercator(latitude: baseLat * .pi / 180.0, longitude: baseLng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let flatState = FlatRenderState(pan: flatPan, renderMapSize: renderMapSize)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: baseLat * .pi / 180.0, renderMapSize: renderMapSize))

        // 5 kit buildings laid out cleanly across a foreground row south of the Gherkin
        // (well within 600 m of the camera, unobstructed sightlines, distinct terrain lifts).
        let kitTileKey = "15/16376/10894"
        let kitSpecs: [(label: String, osmId: UInt64, seed: Float, eastM: Float, northM: Float, heightM: Float, liftM: Float)] = [
            ("Kit Building 1", 901_001, 0.11, -140, -160, 22, 18.0),
            ("Kit Building 2", 901_002, 0.22,  -70, -160, 28, 24.0),
            ("Kit Building 3", 901_003, 0.33,    0, -160, 18, 30.0),
            ("Kit Building 4", 901_004, 0.44,   70, -160, 34, 36.0),
            ("Kit Building 5", 901_005, 0.55,  140, -160, 24, 42.0),
        ]
        let kitSpans = kitSpecs.map { spec in
            EndureBuildingPickSpan(
                osmId: spec.osmId,
                seed: spec.seed,
                minMeters: SIMD3<Float>(spec.eastM - 12, 0, spec.northM - 12),
                maxMeters: SIMD3<Float>(spec.eastM + 12, spec.heightM, spec.northM + 12)
            )
        }
        let kitInstances = kitSpecs.map { spec in
            var m = matrix_identity_float4x4
            m.columns.3 = SIMD4<Float>(spec.eastM, spec.northM, 0, 1)
            return EndureKitTileInstance(zUpMatrix: m, flags: 0, seed: spec.seed)
        }
        let controller = ImmersiveMapEndureController()
        controller.upsertKitTileInstances(
            tileKey: kitTileKey,
            tileLat: baseLat,
            tileLng: baseLng,
            instances: kitInstances,
            ranges: [EndureKitTileRange(moduleKey: "london/kit_mod", firstInstance: 0, instanceCount: kitInstances.count)],
            buildingPickSpans: kitSpans
        )
        let kitTiles = controller.snapshot().kitTiles
        XCTAssertEqual(kitTiles[kitTileKey]?.buildingPickSpans.count, 5)

        // 3 archive/landmark models:
        // (1) Real decoded baked Gherkin landmark (tile 14/8188/5447)
        // (2) Photo-mesh OSM building photo_osm_way_836474103
        // (3) Landmark lmk_lowpoly_statue_of_liberty
        let gherkinTile = gherkinContents.tile
        let gherkinPlacement = ModelTileRenderSubsystem.placement(of: gherkinTile, worldWrap: 0, flatRenderState: flatState)
        var gherkinToWorld = gherkinPlacement.modelMatrix
        gherkinToWorld.columns.3.z += 25.0 * upm

        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: baseLat * .pi / 180.0,
            longitude: baseLng * .pi / 180.0,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )
        let localArchiveMatrix = simd_float4x4(columns: (
            SIMD4<Float>(upm, 0, 0, 0),
            SIMD4<Float>(0, upm, 0, 0),
            SIMD4<Float>(0, 0, upm, 0),
            SIMD4<Float>(originXY.x, originXY.y, 20.0 * upm, 1)
        ))
        let photoPickable = ModelTilePickableModel(
            id: "photo_osm_way_836474103",
            isLandmark: false,
            latitude: baseLat + 0.0003,
            longitude: baseLng - 0.0025,
            altitudeMeters: 0,
            boundsMin: SIMD3<Float>(-190, 20, 0),
            boundsMax: SIMD3<Float>(-155, 55, 42),
            primaryOsmId: ModelTileMesh.parsePhotoOsmId(from: "photo_osm_way_836474103")
        )
        let libertyPickable = ModelTilePickableModel(
            id: "lmk_lowpoly_statue_of_liberty",
            isLandmark: true,
            latitude: baseLat + 0.0003,
            longitude: baseLng + 0.0025,
            altitudeMeters: 0,
            boundsMin: SIMD3<Float>(155, 20, 0),
            boundsMax: SIMD3<Float>(190, 55, 93),
            primaryOsmId: 32_965_412
        )

        let drawnArchiveTiles: [DrawnArchiveModelTile] = [
            DrawnArchiveModelTile(
                tileKey: "\(gherkinTile.z)/\(gherkinTile.x)/\(gherkinTile.y)",
                modelMatrix: gherkinToWorld,
                inverseModelMatrix: simd_inverse(gherkinToWorld),
                landmarksOnly: false,
                pickableModels: [gherkinPickable]
            ),
            DrawnArchiveModelTile(
                tileKey: "15/16376/10895",
                modelMatrix: localArchiveMatrix,
                inverseModelMatrix: simd_inverse(localArchiveMatrix),
                landmarksOnly: false,
                pickableModels: [photoPickable, libertyPickable]
            ),
        ]

        // Helper: project a lifted 3D world point through a perspective camera looking at it, then pick via EndurePickMath.
        let viewport = CGSize(width: 800, height: 600)
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.65, aspect: Float(viewport.width / viewport.height), near: 1 * upm, far: 4000 * upm)

        func projectToViewport(_ worldPoint: SIMD3<Float>, pv: simd_float4x4) -> CGPoint {
            let clip = pv * SIMD4<Float>(worldPoint, 1.0)
            let ndc = SIMD2<Float>(clip.x / clip.w, clip.y / clip.w)
            return CGPoint(
                x: CGFloat((ndc.x + 1.0) * 0.5) * viewport.width,
                y: CGFloat((1.0 - ndc.y) * 0.5) * viewport.height
            )
        }

        // Single angled camera positioned 340 m south and 220 m up so all 5 kit buildings (within ~270..330 m < 600 m)
        // and all 3 archive/landmark models have clean, unobstructed sightlines.
        let cameraEye = SIMD3<Float>(originXY.x, originXY.y - 340 * upm, 220 * upm)
        let cameraTarget = SIMD3<Float>(originXY.x, originXY.y - 40 * upm, 45 * upm)
        let pv = proj * Matrix.lookAt(eye: cameraEye, center: cameraTarget, up: SIMD3<Float>(0, 0, 1))

        let frameState = EndurePickFrameState(
            projectionView: pv,
            inverseProjectionView: pv.inverse,
            cameraEyeWorld: cameraEye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 16.0,
            reliefDatumMetres: 0,
            reliefStrength: 1.0,
            reliefUnitsPerMetre: upm,
            kitLiftsByTile: [kitTileKey: kitSpecs.map(\.liftM)],
            activeKitTileKeys: [kitTileKey],
            drawnArchiveModelTiles: drawnArchiveTiles
        )

        var rows: [String] = []
        rows.append("| # | Target | kind | osmId | modelId | landmarkSlug | seed | distanceMeters |")
        rows.append("|---|---|---|---|---|---|---|---|")

        // Pick all 5 kit buildings by projecting their lifted centres.
        for (idx, spec) in kitSpecs.enumerated() {
            let worldCenter = SIMD3<Float>(
                originXY.x + spec.eastM * upm,
                originXY.y + spec.northM * upm,
                (spec.liftM + spec.heightM * 0.5) * upm
            )
            let screenPt = projectToViewport(worldCenter, pv: pv)
            let hit = EndurePickMath.pick(
                viewPoint: screenPt,
                viewportSize: viewport,
                frameState: frameState,
                instancedBatches: [:],
                buildingTiles: [:],
                kitTiles: kitTiles,
                waterTiles: [:],
                elevationSampler: nil,
                sceneModelHitTester: nil
            )
            guard case let .proceduralBuilding(_, osmId, seed, _, _, distM, modelId, landmarkSlug) = hit else {
                XCTFail("Row \(idx + 1) (\(spec.label)) expected proceduralBuilding hit, got \(String(describing: hit))")
                continue
            }
            XCTAssertEqual(osmId, spec.osmId)
            XCTAssertEqual(seed, spec.seed, accuracy: 1e-5)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
            rows.append("| \(idx + 1) | \(spec.label) | building | \(osmId) | nil | nil | \(String(format: "%.2f", seed)) | \(String(format: "%.1f", distM)) |")
        }

        // Pick all 3 archive/landmark models by projecting their lifted centres.
        let archiveTargets: [(label: String, model: ModelTilePickableModel, matrix: simd_float4x4)] = [
            ("Archive Landmark 1 (Gherkin)", gherkinPickable, gherkinToWorld),
            ("Archive Photo Building 2", photoPickable, localArchiveMatrix),
            ("Archive Landmark 3 (Liberty)", libertyPickable, localArchiveMatrix),
        ]
        for (offset, target) in archiveTargets.enumerated() {
            let localCenter = (target.model.boundsMin + target.model.boundsMax) * 0.5
            let worldCenter = (target.matrix * SIMD4<Float>(localCenter, 1.0)).xyz
            let screenPt = projectToViewport(worldCenter, pv: pv)
            let hit = EndurePickMath.pick(
                viewPoint: screenPt,
                viewportSize: viewport,
                frameState: frameState,
                instancedBatches: [:],
                buildingTiles: [:],
                kitTiles: kitTiles,
                waterTiles: [:],
                elevationSampler: nil,
                sceneModelHitTester: nil
            )
            guard case let .proceduralBuilding(_, osmId, seed, _, _, distM, modelId, landmarkSlug) = hit else {
                XCTFail("Row \(6 + offset) (\(target.label)) expected proceduralBuilding hit, got \(String(describing: hit))")
                continue
            }
            XCTAssertEqual(osmId, target.model.primaryOsmId ?? 0)
            XCTAssertEqual(seed, 0)
            XCTAssertEqual(modelId, target.model.id)
            XCTAssertEqual(landmarkSlug, target.model.isLandmark ? target.model.id : nil)
            rows.append("| \(6 + offset) | \(target.label) | building | \(osmId) | \(modelId ?? "nil") | \(landmarkSlug ?? "nil") | \(String(format: "%.2f", seed)) | \(String(format: "%.1f", distM)) |")
        }

        XCTAssertEqual(rows.count, 10) // header + separator + 8 rows
        print("SWIFT_PICK_PROOF_BEGIN\n" + rows.joined(separator: "\n") + "\nSWIFT_PICK_PROOF_END")
    }

    // MARK: - 6. Unified Nearest-Solid Ray Priority (Prop Behind Building vs Prop In Front of Building)

    func testPropBehindBuildingRayHitsBuilding() {
        let lat = 51.5145
        let lng = -0.0803
        let renderMapSize = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: lat * .pi / 180.0, renderMapSize: renderMapSize))
        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: lat * .pi / 180.0,
            longitude: lng * .pi / 180.0,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )

        // Camera at y = -200m looking north (+Y) along z = 15m.
        let eye = SIMD3<Float>(originXY.x, originXY.y - 200 * upm, 15 * upm)
        let center = SIMD3<Float>(originXY.x, originXY.y, 15 * upm)
        let view = Matrix.lookAt(eye: eye, center: center, up: SIMD3<Float>(0, 0, 1))
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 1000 * upm)
        let pv = proj * view
        let centerPt = CGPoint(x: 50, y: 50)
        let viewport = CGSize(width: 100, height: 100)

        // Prop placed BEHIND the building at northOffset = +60m (sphere entry at +50m -> ~249m from near plane).
        let behindPropGeo = EndurePickMath.geoCoordinate(
            fromFlatWorldXY: SIMD2<Float>(originXY.x, originXY.y + 60 * upm),
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )
        let behindPropBatch: [String: EndureInstancedBatchPayload] = [
            "trees": EndureInstancedBatchPayload(
                batchKey: "trees",
                assetId: "oak",
                instances: [
                    EndureInstanceInput(
                        id: "prop-behind",
                        latitude: behindPropGeo.latitude,
                        longitude: behindPropGeo.longitude,
                        elevationMeters: 10,
                        boundingRadiusMeters: 10
                    )
                ],
                revision: 1
            )
        ]

        // Building spans [-10m, +10m] in north (entry at -10m -> ~189m from near plane), strictly closer than prop (+50m).
        let procTileKey = "15/16376/10894"
        let procTiles: [String: EndureProceduralBuildingTilePayload] = [
            procTileKey: EndureProceduralBuildingTilePayload(
                key: procTileKey,
                tile: Tile(x: 16376, y: 10894, z: 15),
                tileLat: lat,
                tileLng: lng,
                vertices: Data(),
                opaqueIndices: Data(),
                contactIndices: Data(),
                buildingPickSpans: [
                    EndureBuildingPickSpan(
                        osmId: 500_001,
                        seed: 0.51,
                        minMeters: SIMD3<Float>(-10, 0, -10),
                        maxMeters: SIMD3<Float>(10, 40, 10)
                    )
                ],
                revision: 1
            )
        ]
        let kitTiles: [String: EndureKitTilePayload] = [
            procTileKey: EndureKitTilePayload(
                tileKey: procTileKey,
                tileLat: lat,
                tileLng: lng,
                instances: [EndureKitTileInstance(zUpMatrix: matrix_identity_float4x4, flags: 0, seed: 0.62)],
                ranges: [EndureKitTileRange(moduleKey: "m", firstInstance: 0, instanceCount: 1)],
                buildingPickSpans: [
                    EndureBuildingPickSpan(
                        osmId: 500_002,
                        seed: 0.62,
                        minMeters: SIMD3<Float>(-10, 0, -10),
                        maxMeters: SIMD3<Float>(10, 40, 10)
                    )
                ],
                revision: 1
            )
        ]

        // Archive model in non-unit tile coordinates (4 local units per metre -> scale = 0.25 * upm).
        let archiveScale = 0.25 * upm
        let archiveModelMatrix = simd_float4x4(columns: (
            SIMD4<Float>(archiveScale, 0, 0, 0),
            SIMD4<Float>(0, archiveScale, 0, 0),
            SIMD4<Float>(0, 0, archiveScale, 0),
            SIMD4<Float>(originXY.x, originXY.y, 0, 1)
        ))
        let drawnArchiveTile = DrawnArchiveModelTile(
            tileKey: "14/8188/5447",
            modelMatrix: archiveModelMatrix,
            inverseModelMatrix: simd_inverse(archiveModelMatrix),
            landmarksOnly: false,
            pickableModels: [
                ModelTilePickableModel(
                    id: "lmk_polygonia_gherkin_tower",
                    isLandmark: true,
                    latitude: lat,
                    longitude: lng,
                    altitudeMeters: 0,
                    boundsMin: SIMD3<Float>(-40, -40, 0),
                    boundsMax: SIMD3<Float>(40, 40, 160),
                    primaryOsmId: 500_003
                )
            ]
        )

        let baseFrameState = EndurePickFrameState(
            projectionView: pv,
            inverseProjectionView: pv.inverse,
            cameraEyeWorld: eye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 16.0,
            reliefDatumMetres: 0,
            reliefStrength: 0,
            reliefUnitsPerMetre: 0
        )

        // 1) Prop BEHIND procedural building -> procedural building wins.
        let procHit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: baseFrameState,
            instancedBatches: behindPropBatch,
            buildingTiles: procTiles,
            kitTiles: [:],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(_, osmId, seed, _, _, distM, modelId, _) = procHit {
            XCTAssertEqual(osmId, 500_001)
            XCTAssertEqual(seed, 0.51, accuracy: 1e-5)
            XCTAssertNil(modelId)
            XCTAssertEqual(distM, 189.0, accuracy: 2.0)
        } else {
            XCTFail("Expected procedural building in front of prop to win, got \(String(describing: procHit))")
        }

        // 2) Prop BEHIND kit building span -> kit building wins.
        let kitHit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: baseFrameState,
            instancedBatches: behindPropBatch,
            buildingTiles: [:],
            kitTiles: kitTiles,
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(_, osmId, seed, _, _, distM, modelId, _) = kitHit {
            XCTAssertEqual(osmId, 500_002)
            XCTAssertEqual(seed, 0.62, accuracy: 1e-5)
            XCTAssertNil(modelId)
            XCTAssertEqual(distM, 189.0, accuracy: 2.0)
        } else {
            XCTFail("Expected kit building in front of prop to win, got \(String(describing: kitHit))")
        }

        // 3) Prop BEHIND scaled tile-space archive model -> archive model wins.
        let archiveFrameState = EndurePickFrameState(
            projectionView: pv,
            inverseProjectionView: pv.inverse,
            cameraEyeWorld: eye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 16.0,
            reliefDatumMetres: 0,
            reliefStrength: 0,
            reliefUnitsPerMetre: 0,
            drawnArchiveModelTiles: [drawnArchiveTile]
        )
        let archiveHit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: archiveFrameState,
            instancedBatches: behindPropBatch,
            buildingTiles: [:],
            kitTiles: [:],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(_, osmId, _, _, _, distM, modelId, landmarkSlug) = archiveHit {
            XCTAssertEqual(osmId, 500_003)
            XCTAssertEqual(modelId, "lmk_polygonia_gherkin_tower")
            XCTAssertEqual(landmarkSlug, "lmk_polygonia_gherkin_tower")
            XCTAssertEqual(distM, 189.0, accuracy: 2.0)
        } else {
            XCTFail("Expected archive model in front of prop to win, got \(String(describing: archiveHit))")
        }
    }

    func testPropInFrontOfBuildingRayHitsProp() {
        let lat = 51.5145
        let lng = -0.0803
        let renderMapSize = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: lat * .pi / 180.0, renderMapSize: renderMapSize))
        let originXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: lat * .pi / 180.0,
            longitude: lng * .pi / 180.0,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )

        // Camera at y = -200m looking north (+Y) along z = 15m.
        let eye = SIMD3<Float>(originXY.x, originXY.y - 200 * upm, 15 * upm)
        let center = SIMD3<Float>(originXY.x, originXY.y, 15 * upm)
        let view = Matrix.lookAt(eye: eye, center: center, up: SIMD3<Float>(0, 0, 1))
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 1000 * upm)
        let pv = proj * view
        let centerPt = CGPoint(x: 50, y: 50)
        let viewport = CGSize(width: 100, height: 100)

        // Prop placed IN FRONT OF the building at northOffset = -60m (sphere entry at -70m -> ~129m from near plane).
        let frontPropGeo = EndurePickMath.geoCoordinate(
            fromFlatWorldXY: SIMD2<Float>(originXY.x, originXY.y - 60 * upm),
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )
        let frontPropBatch: [String: EndureInstancedBatchPayload] = [
            "trees": EndureInstancedBatchPayload(
                batchKey: "trees",
                assetId: "oak",
                instances: [
                    EndureInstanceInput(
                        id: "prop-front",
                        latitude: frontPropGeo.latitude,
                        longitude: frontPropGeo.longitude,
                        elevationMeters: 10,
                        boundingRadiusMeters: 10
                    )
                ],
                revision: 1
            )
        ]

        // Building spans [-10m, +10m] in north (entry at -10m -> ~189m from near plane), strictly behind prop (-70m).
        let procTileKey = "15/16376/10894"
        let procTiles: [String: EndureProceduralBuildingTilePayload] = [
            procTileKey: EndureProceduralBuildingTilePayload(
                key: procTileKey,
                tile: Tile(x: 16376, y: 10894, z: 15),
                tileLat: lat,
                tileLng: lng,
                vertices: Data(),
                opaqueIndices: Data(),
                contactIndices: Data(),
                buildingPickSpans: [
                    EndureBuildingPickSpan(
                        osmId: 600_001,
                        seed: 0.71,
                        minMeters: SIMD3<Float>(-10, 0, -10),
                        maxMeters: SIMD3<Float>(10, 40, 10)
                    )
                ],
                revision: 1
            )
        ]
        let kitTiles: [String: EndureKitTilePayload] = [
            procTileKey: EndureKitTilePayload(
                tileKey: procTileKey,
                tileLat: lat,
                tileLng: lng,
                instances: [EndureKitTileInstance(zUpMatrix: matrix_identity_float4x4, flags: 0, seed: 0.82)],
                ranges: [EndureKitTileRange(moduleKey: "m", firstInstance: 0, instanceCount: 1)],
                buildingPickSpans: [
                    EndureBuildingPickSpan(
                        osmId: 600_002,
                        seed: 0.82,
                        minMeters: SIMD3<Float>(-10, 0, -10),
                        maxMeters: SIMD3<Float>(10, 40, 10)
                    )
                ],
                revision: 1
            )
        ]

        // Archive model in coarse local units (1 local unit = 4 metres -> scale = 4.0 * upm) so any
        // unscaled local-space t would falsely look 4x closer than world t.
        let archiveScale = 4.0 * upm
        let archiveModelMatrix = simd_float4x4(columns: (
            SIMD4<Float>(archiveScale, 0, 0, 0),
            SIMD4<Float>(0, archiveScale, 0, 0),
            SIMD4<Float>(0, 0, archiveScale, 0),
            SIMD4<Float>(originXY.x, originXY.y, 0, 1)
        ))
        let drawnArchiveTile = DrawnArchiveModelTile(
            tileKey: "14/8188/5447",
            modelMatrix: archiveModelMatrix,
            inverseModelMatrix: simd_inverse(archiveModelMatrix),
            landmarksOnly: false,
            pickableModels: [
                ModelTilePickableModel(
                    id: "lmk_polygonia_gherkin_tower",
                    isLandmark: true,
                    latitude: lat,
                    longitude: lng,
                    altitudeMeters: 0,
                    boundsMin: SIMD3<Float>(-2.5, -2.5, 0),
                    boundsMax: SIMD3<Float>(2.5, 2.5, 10),
                    primaryOsmId: 600_003
                )
            ]
        )

        let baseFrameState = EndurePickFrameState(
            projectionView: pv,
            inverseProjectionView: pv.inverse,
            cameraEyeWorld: eye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 16.0,
            reliefDatumMetres: 0,
            reliefStrength: 0,
            reliefUnitsPerMetre: 0
        )

        // 1) Prop IN FRONT OF procedural building -> prop wins.
        let hitVsProc = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: baseFrameState,
            instancedBatches: frontPropBatch,
            buildingTiles: procTiles,
            kitTiles: [:],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .prop(batchKey, assetId, instanceId, _, _, distM) = hitVsProc {
            XCTAssertEqual(batchKey, "trees")
            XCTAssertEqual(assetId, "oak")
            XCTAssertEqual(instanceId, "prop-front")
            XCTAssertEqual(distM, 129.0, accuracy: 2.0)
        } else {
            XCTFail("Expected prop in front of procedural building to win, got \(String(describing: hitVsProc))")
        }

        // 2) Prop IN FRONT OF kit building span -> prop wins.
        let hitVsKit = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: baseFrameState,
            instancedBatches: frontPropBatch,
            buildingTiles: [:],
            kitTiles: kitTiles,
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .prop(batchKey, assetId, instanceId, _, _, distM) = hitVsKit {
            XCTAssertEqual(batchKey, "trees")
            XCTAssertEqual(assetId, "oak")
            XCTAssertEqual(instanceId, "prop-front")
            XCTAssertEqual(distM, 129.0, accuracy: 2.0)
        } else {
            XCTFail("Expected prop in front of kit building to win, got \(String(describing: hitVsKit))")
        }

        // 3) Prop IN FRONT OF scaled tile-space archive model -> prop wins.
        let archiveFrameState = EndurePickFrameState(
            projectionView: pv,
            inverseProjectionView: pv.inverse,
            cameraEyeWorld: eye,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            planningZoom: 16.0,
            reliefDatumMetres: 0,
            reliefStrength: 0,
            reliefUnitsPerMetre: 0,
            drawnArchiveModelTiles: [drawnArchiveTile]
        )
        let hitVsArchive = EndurePickMath.pick(
            viewPoint: centerPt,
            viewportSize: viewport,
            frameState: archiveFrameState,
            instancedBatches: frontPropBatch,
            buildingTiles: [:],
            kitTiles: [:],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .prop(batchKey, assetId, instanceId, _, _, distM) = hitVsArchive {
            XCTAssertEqual(batchKey, "trees")
            XCTAssertEqual(assetId, "oak")
            XCTAssertEqual(instanceId, "prop-front")
            XCTAssertEqual(distM, 129.0, accuracy: 2.0)
        } else {
            XCTFail("Expected prop in front of archive model to win, got \(String(describing: hitVsArchive))")
        }
    }

    // MARK: - 7. Task 6b: Non-zero osmId Verification Across Kit, Procedural, bm_, ImmersiveMap, lmk_, photo_

    func testPickPopulatesNonZeroOsmIdAcrossKitProceduralAndAllArchiveModelTypes() {
        let lat = 51.5387
        let lng = -0.0166
        let renderMapSize = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: lat * .pi / 180.0, renderMapSize: renderMapSize))
        let originXY = ImmersiveMapProjection.flatWorldPosition(latitude: lat * .pi / 180.0,
                                                                longitude: lng * .pi / 180.0,
                                                                flatRenderPan: flatPan,
                                                                renderMapSize: renderMapSize)

        // Verify resolvePrimaryOsmId & parseModelOsmId across all archive model ID conventions.
        let bmReplacedModel = ModelTileContents.Model(
            id: "bm_london_stadium",
            latitude: lat, longitude: lng,
            replacedBuildings: [.init(element: .way(900_003), mapTileZoom: 15)],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )
        let bmWayIdOnlyModel = ModelTileContents.Model(
            id: "bm_way_900004",
            latitude: lat, longitude: lng,
            replacedBuildings: [],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )
        let bmNumericIdOnlyModel = ModelTileContents.Model(
            id: "bm_900005",
            latitude: lat, longitude: lng,
            replacedBuildings: [],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )
        let immersiveMapWayModel = ModelTileContents.Model(
            id: "way/900006",
            latitude: lat, longitude: lng,
            replacedBuildings: [],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )
        let immersiveMapSkipZeroReplaced = ModelTileContents.Model(
            id: "immersivemap_model",
            latitude: lat, longitude: lng,
            replacedBuildings: [
                .init(element: .way(0), mapTileZoom: 15),
                .init(element: .relation(900_007), mapTileZoom: 14),
            ],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )
        let lmkModel = ModelTileContents.Model(
            id: "lmk_london_stadium",
            latitude: lat, longitude: lng,
            replacedBuildings: [.init(element: .relation(900_008), mapTileZoom: 15)],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )
        let photoModel = ModelTileContents.Model(
            id: "photo_osm_way_900009",
            latitude: lat, longitude: lng,
            replacedBuildings: [],
            firstIndex: 0, indexCount: 6,
            boundsMinimum: SIMD3<Float>(-10, -10, 0),
            boundsMaximum: SIMD3<Float>(10, 10, 30)
        )

        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: bmReplacedModel), 900_003)
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: bmWayIdOnlyModel), 900_004)
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: bmNumericIdOnlyModel), 900_005)
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: immersiveMapWayModel), 900_006)
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: immersiveMapSkipZeroReplaced), 900_007)
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: lmkModel), 900_008)
        XCTAssertEqual(ModelTileMesh.resolvePrimaryOsmId(for: photoModel), 900_009)
        XCTAssertNil(ModelTileMesh.parseModelOsmId(from: "bm_30stMary"))
        XCTAssertNil(ModelTileMesh.parseModelOsmId(from: "lmk_30_st_mary_axe"))

        // End-to-end ray-pick through EndurePickMath.pick(...) verifying non-zero osmId on every source.
        let eye = SIMD3<Float>(0, -120 * upm, 15 * upm)
        let center = SIMD3<Float>(0, 0, 15 * upm)
        let pv = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 1000 * upm)
            * Matrix.lookAt(eye: eye, center: center, up: SIMD3<Float>(0, 0, 1))
        let viewport = CGSize(width: 100, height: 100)
        let centerPt = CGPoint(x: 50, y: 50)
        let archiveMat = simd_float4x4(columns: (
            SIMD4<Float>(upm, 0, 0, 0),
            SIMD4<Float>(0, upm, 0, 0),
            SIMD4<Float>(0, 0, upm, 0),
            SIMD4<Float>(originXY.x, originXY.y, 0, 1)
        ))
        let archiveInv = simd_inverse(archiveMat)

        // 1. Kit building -> osmId 700_001
        let kitTile = EndureKitTilePayload(
            tileKey: "15/16382/10890",
            tileLat: lat, tileLng: lng,
            instances: [EndureKitTileInstance(zUpMatrix: matrix_identity_float4x4, flags: 0, seed: 0.25)],
            ranges: [EndureKitTileRange(moduleKey: "m", firstInstance: 0, instanceCount: 1)],
            buildingPickSpans: [EndureBuildingPickSpan(osmId: 700_001, seed: 0.25,
                                                       minMeters: SIMD3<Float>(-10, 0, -10),
                                                       maxMeters: SIMD3<Float>(10, 30, 10))],
            revision: 1
        )
        let baseFrame = EndurePickFrameState(projectionView: pv, inverseProjectionView: pv.inverse,
                                             cameraEyeWorld: eye, flatRenderPan: flatPan,
                                             renderMapSize: renderMapSize, isFlatMode: true,
                                             planningZoom: 16.0, reliefDatumMetres: 0,
                                             reliefStrength: 0, reliefUnitsPerMetre: 0)
        if case let .proceduralBuilding(_, osmId, _, _, _, _, modelId, landmarkSlug) = EndurePickMath.pick(
            viewPoint: centerPt, viewportSize: viewport, frameState: baseFrame,
            instancedBatches: [:], buildingTiles: [:], kitTiles: [kitTile.tileKey: kitTile],
            waterTiles: [:], elevationSampler: nil, sceneModelHitTester: nil
        ) {
            XCTAssertEqual(osmId, 700_001)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected kit building hit")
        }

        // 2. Procedural building -> osmId 800_002
        let procTile = EndureProceduralBuildingTilePayload(
            key: "15/16382/10890", tile: Tile(x: 16382, y: 10890, z: 15),
            tileLat: lat, tileLng: lng,
            vertices: Data(), opaqueIndices: Data(), contactIndices: Data(),
            buildingPickSpans: [EndureBuildingPickSpan(osmId: 800_002, seed: 0.5,
                                                       minMeters: SIMD3<Float>(-10, 0, -10),
                                                       maxMeters: SIMD3<Float>(10, 30, 10))],
            revision: 1
        )
        if case let .proceduralBuilding(_, osmId, _, _, _, _, _, _) = EndurePickMath.pick(
            viewPoint: centerPt, viewportSize: viewport, frameState: baseFrame,
            instancedBatches: [:], buildingTiles: [procTile.key: procTile], kitTiles: [:],
            waterTiles: [:], elevationSampler: nil, sceneModelHitTester: nil
        ) {
            XCTAssertEqual(osmId, 800_002)
        } else {
            XCTFail("Expected procedural building hit")
        }

        // 3. All archive model categories (bm_, ImmersiveMap, lmk_, photo_) -> exact non-zero osmId
        let archiveCases: [(ModelTileContents.Model, UInt64, Bool)] = [
            (bmReplacedModel, 900_003, false),
            (bmWayIdOnlyModel, 900_004, false),
            (bmNumericIdOnlyModel, 900_005, false),
            (immersiveMapWayModel, 900_006, false),
            (immersiveMapSkipZeroReplaced, 900_007, false),
            (lmkModel, 900_008, true),
            (photoModel, 900_009, false),
        ]
        for (rawModel, expectedOsmId, expectLandmark) in archiveCases {
            let pickables = ModelTileMesh.makePickableModels(from: [rawModel])
            let drawn = DrawnArchiveModelTile(tileKey: "15/16382/10890",
                                              modelMatrix: archiveMat,
                                              inverseModelMatrix: archiveInv,
                                              landmarksOnly: false,
                                              pickableModels: pickables)
            let frame = EndurePickFrameState(projectionView: pv, inverseProjectionView: pv.inverse,
                                             cameraEyeWorld: eye, flatRenderPan: flatPan,
                                             renderMapSize: renderMapSize, isFlatMode: true,
                                             planningZoom: 16.0, reliefDatumMetres: 0,
                                             reliefStrength: 0, reliefUnitsPerMetre: 0,
                                             drawnArchiveModelTiles: [drawn])
            if case let .proceduralBuilding(_, osmId, _, _, _, _, modelId, landmarkSlug) = EndurePickMath.pick(
                viewPoint: centerPt, viewportSize: viewport, frameState: frame,
                instancedBatches: [:], buildingTiles: [:], kitTiles: [:],
                waterTiles: [:], elevationSampler: nil, sceneModelHitTester: nil
            ) {
                XCTAssertEqual(osmId, expectedOsmId, "Wrong osmId for model \(rawModel.id)")
                XCTAssertGreaterThan(osmId, 0)
                XCTAssertEqual(modelId, rawModel.id)
                XCTAssertEqual(landmarkSlug, expectLandmark ? rawModel.id : nil)
            } else {
                XCTFail("Expected archive model hit for \(rawModel.id)")
            }
        }
    }
}
