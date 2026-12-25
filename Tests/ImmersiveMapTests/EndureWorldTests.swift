// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

@testable import ImmersiveMap
import CoreGraphics
import Metal
import simd
import XCTest

final class EndureWorldTests: XCTestCase {
    // MARK: - 1. Struct Layout Size & Alignment Parity Tests

    func testUniformAndVertexStructLayoutParity() {
        // Uniforms: strictly 16-byte aligned and matching Naga-generated Endure Metal shaders
        XCTAssertEqual(MemoryLayout<EndureEnvironmentUniforms>.stride, 160)
        XCTAssertEqual(MemoryLayout<EndureEnvironmentUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureBuildingCamera>.stride, 160)
        XCTAssertEqual(MemoryLayout<EndureBuildingCamera>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureKitCamera>.stride, 160)
        XCTAssertEqual(MemoryLayout<EndureKitCamera>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureBuildingTile>.stride, 80)
        XCTAssertEqual(MemoryLayout<EndureBuildingTile>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureWaterCamera>.stride, 96)
        XCTAssertEqual(MemoryLayout<EndureWaterCamera>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureShadowCascadeUniform>.stride, 112)
        XCTAssertEqual(MemoryLayout<EndureShadowUniform>.stride, 288)
        XCTAssertEqual(MemoryLayout<EndurePostUniform>.stride, 48)
        XCTAssertEqual(MemoryLayout<EndureLightCamera>.stride, 144)
        XCTAssertEqual(MemoryLayout<EndureLightInstance>.stride, 32)
        XCTAssertEqual(MemoryLayout<EndureWaterTile>.stride, 80)
        XCTAssertEqual(MemoryLayout<EndureWaterTile>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureOverlayCamera>.stride, 96)
        XCTAssertEqual(MemoryLayout<EndureOverlayCamera>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureWeatherCamera>.stride, 128)
        XCTAssertEqual(MemoryLayout<EndureWeatherCamera>.alignment, 16)

        // Vertex & instance structs: exact tightly packed stream matching EndureVertexDescriptors
        XCTAssertEqual(MemoryLayout<EndureBuildingVertex>.stride, 56)
        XCTAssertEqual(MemoryLayout<EndureInstancedVertex>.stride, 36)
        XCTAssertEqual(MemoryLayout<EndureInstanceRecord>.stride, 80)
        XCTAssertEqual(MemoryLayout<EndureInstanceRecord>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureWaterVertex>.stride, 40)
        XCTAssertEqual(MemoryLayout<EndureRouteVertex>.stride, 36)
        XCTAssertEqual(MemoryLayout<EndureVolumeVertex>.stride, 44)
        XCTAssertEqual(MemoryLayout<EndureLightningVertex>.stride, 16)
        XCTAssertEqual(MemoryLayout<EndureCloudDomeVertex>.stride, 12)
        XCTAssertEqual(MemoryLayout<EndureRasterOverlayVertex>.stride, 20)

        // Tree-pattern kit tile & split relief structs
        XCTAssertEqual(MemoryLayout<EndureKitVertex>.stride, 32)
        XCTAssertEqual(MemoryLayout<EndureKitTileInstance>.stride, 64)
        XCTAssertEqual(MemoryLayout<EndureKitTileInstance>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureKitTileUniform>.stride, 80)
        XCTAssertEqual(MemoryLayout<EndureKitTileUniform>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureBuildingReliefUniforms>.stride, 32)
        XCTAssertEqual(MemoryLayout<EndureBuildingReliefUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<EndureSurfaceReliefUniforms>.stride, 32)
        XCTAssertEqual(MemoryLayout<EndureSurfaceReliefUniforms>.alignment, 16)
    }

    // MARK: - 2. ReplacedBuildings Suppression & No-Double-Buildings Tests

    func testReplacedBuildingsSupportsAppHiddenIdsAndProceduralCoveredTiles() {
        var replaced = ReplacedBuildings.none
        XCTAssertTrue(replaced.isEmpty)

        // ModelArchive zoom-scoped IDs + appHiddenOsmIds union cleanly
        replaced.formUnion(byMapTileZoom: [15: [101, 102]])
        replaced.appHiddenOsmIds = [201, 202]
        XCTAssertFalse(replaced.isEmpty)
        XCTAssertEqual(replaced.allModelArchiveIds, [101, 102])
        XCTAssertEqual(replaced.ids(forMapTileZoom: 15), [101, 102, 201, 202])
        XCTAssertEqual(replaced.ids(forMapTileZoom: 14), [201, 202])
        XCTAssertEqual(replaced.ids(forMapTileZoom: 16), [101, 102, 201, 202])

        // Procedural covered tiles suppress exact tile, child tiles, and 4-quarter parents
        let z15NW = Tile(x: 100, y: 200, z: 15)
        let z15NE = Tile(x: 101, y: 200, z: 15)
        let z15SW = Tile(x: 100, y: 201, z: 15)
        let z15SE = Tile(x: 101, y: 201, z: 15)
        let z14Parent = Tile(x: 50, y: 100, z: 14)
        let z16Child = Tile(x: 200, y: 400, z: 16)
        let z15Other = Tile(x: 999, y: 999, z: 15)

        replaced.proceduralCoveredTiles.insert(z15NW)
        XCTAssertTrue(replaced.isTileCoveredByProcedural(z15NW))
        XCTAssertTrue(replaced.isTileCoveredByProcedural(z16Child), "Finer child tile of covered z15 must be suppressed")
        XCTAssertFalse(replaced.isTileCoveredByProcedural(z15Other))
        XCTAssertFalse(replaced.isTileCoveredByProcedural(z14Parent), "Parent with only 1 of 4 covered quarters stays partially visible")
        XCTAssertEqual(replaced.visibleQuarterMask(for: z14Parent), 0b1110, "Quarter 0 (NW) is masked out while quarters 1-3 remain visible")

        // Covering all 4 z15 children suppresses the z14 parent completely
        replaced.proceduralCoveredTiles.formUnion([z15NE, z15SW, z15SE])
        XCTAssertTrue(replaced.isTileCoveredByProcedural(z14Parent))
        XCTAssertEqual(replaced.visibleQuarterMask(for: z14Parent), 0)

        // D-02: Multi-zoom suppression (z+2): a z15 tile clears its containing quarter of a z13 grandparent!
        var multiZoom = ReplacedBuildings.none
        let z13Grandparent = Tile(x: 1317, y: 3177, z: 13)
        let z15InNWQuarter = Tile(x: 5269, y: 12708, z: 15) // parent z14 = (2634, 6354) = NW quarter (bit 0)
        multiZoom.proceduralCoveredTiles.insert(z15InNWQuarter)
        XCTAssertFalse(multiZoom.isTileCoveredByProcedural(z13Grandparent))
        XCTAssertEqual(multiZoom.visibleQuarterMask(for: z13Grandparent), 0b1110,
                       "z15 covered descendant must clear its containing z14 quarter on z13 grandparent")

        // Covering one z15 tile in each of the 4 z14 quarters suppresses the entire z13 grandparent
        let z15InNE = Tile(x: 5270, y: 12708, z: 15) // z14 (2635, 6354) -> bit 1
        let z15InSW = Tile(x: 5268, y: 12710, z: 15) // z14 (2634, 6355) -> bit 2
        let z15InSE = Tile(x: 5270, y: 12710, z: 15) // z14 (2635, 6355) -> bit 3
        multiZoom.proceduralCoveredTiles.formUnion([z15InNE, z15InSW, z15InSE])
        XCTAssertTrue(multiZoom.isTileCoveredByProcedural(z13Grandparent))
        XCTAssertEqual(multiZoom.visibleQuarterMask(for: z13Grandparent), 0)
    }

    // MARK: - 3. Environment Sync & Weather Pacing Tests

    func testEnvironmentSyncsSceneSettingsAndWeatherPacing() {
        let base = ImmersiveMapSettings.day
        let nightEnv = EndureEnvironmentSettings(
            sunDirection: SIMD3<Float>(-0.5, 0.35, 0.78),
            nightFactor: 1.0,
            duskFactor: 0.2,
            fogColor: SIMD3<Float>(0.05, 0.08, 0.14),
            iceThicknessCm: 45.0,
            windSpeedMps: 6.0,
            windVector: SIMD2<Float>(0.6, 0.8)
        )
        let synced = nightEnv.applying(to: base)
        XCTAssertEqual(synced.scene.fog.horizonColor, ImmersiveMapRGBCurve(nightEnv.fogColor))
        XCTAssertEqual(synced.scene.groundFog.color, ImmersiveMapRGBCurve(nightEnv.fogColor))
        XCTAssertGreaterThan(synced.scene.light.direction.z, 0.2)
        XCTAssertGreaterThan(synced.scene.starfield.brightnessMax, 0.9)
        // D-14: CSM shadow strength attenuated by (1 - night) -> 0 at nightFactor = 1.0
        XCTAssertEqual(synced.scene.shadows.strength.value(atZoom: 15), 0.0, accuracy: 1e-5)

        // Verify WGSL uniform conversions: Z-up sun swizzle, iceThickness in metres, wind velocity in m/s
        let u = nightEnv.makeUniforms(frameTimeSeconds: 1.0, metersPerWorldUnit: 42.0)
        let expectedSun = simd_normalize(SIMD3<Float>(-0.5, 0.78, 0.35))
        XCTAssertEqual(u.sunDirAndNight.x, expectedSun.x, accuracy: 1e-5)
        XCTAssertEqual(u.sunDirAndNight.y, expectedSun.y, accuracy: 1e-5)
        XCTAssertEqual(u.sunDirAndNight.z, expectedSun.z, accuracy: 1e-5)
        XCTAssertEqual(u.waterParams0.w, 0.45, accuracy: 1e-5, "iceThicknessCm must convert to metres")
        XCTAssertEqual(u.windVecAndPad.x, 3.6, accuracy: 1e-4, "windVecAndPad.xy must be velocity in m/s")
        XCTAssertEqual(u.windVecAndPad.y, 4.8, accuracy: 1e-4)
        XCTAssertEqual(u.windVecAndPad.z, 42.0, accuracy: 1e-5, "windVecAndPad.z must carry metersPerWorldUnit")

        XCTAssertFalse(EndureWeatherSettings.clear.needsContinuousRendering)
        XCTAssertTrue(EndureWeatherSettings(precipMode: .rain, precipIntensity: 0.6).needsContinuousRendering)
        XCTAssertTrue(EndureWeatherSettings(cloudCover: 0.4).needsContinuousRendering)
        XCTAssertTrue(EndureWeatherSettings(lightningFlash: 0.5).needsContinuousRendering)
    }

    // MARK: - 4. Unified Ray-Picking Priority & Geometry Tests

    func testPickPriorityOrderPropsThenBuildingsThenWaterThenSceneModelsThenGround() {
        let lat = 37.422
        let lng = -122.084
        let renderMapSize = 1024.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)

        // Straight-down orthographic camera centered at (0, 0, 10) looking at (0, 0, 0)
        // Maps world x in [-1, 1], y in [-1, 1], z in [10, -10] to clip [-1, 1] x [-1, 1] x [0, 1]
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(0, 0, 0.5, 1)
        ))
        let frameState = EndurePickFrameState(
            projectionView: ortho,
            inverseProjectionView: ortho.inverse,
            cameraEyeWorld: SIMD3<Float>(0, 0, 10),
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            reliefDatumMetres: 0,
            reliefStrength: 0,
            reliefUnitsPerMetre: 0
        )

        let centerPoint = CGPoint(x: 50, y: 50)
        let viewport = CGSize(width: 100, height: 100)

        let propBatch = EndureInstancedBatchPayload(
            batchKey: "trees",
            assetId: "oak",
            instances: [
                EndureInstanceInput(id: "tree-42",
                                    latitude: lat,
                                    longitude: lng,
                                    elevationMeters: 0,
                                    boundingRadiusMeters: 25)
            ],
            revision: 1
        )
        let buildingTile = EndureProceduralBuildingTilePayload(
            key: "15/5270/12708",
            tile: Tile(x: 5270, y: 12708, z: 15),
            tileLat: lat,
            tileLng: lng,
            vertices: Data(),
            opaqueIndices: Data(),
            contactIndices: Data(),
            buildingPickSpans: [
                EndureBuildingPickSpan(osmId: 987654,
                                       seed: 0.42,
                                       minMeters: SIMD3<Float>(-20, 0, -20),
                                       maxMeters: SIMD3<Float>(20, 30, 20))
            ],
            revision: 1
        )
        let waterVerts: [EndureWaterVertex] = [
            EndureWaterVertex(pos: SIMD3<Float>(-50, 0, -50), materialId: 16),
            EndureWaterVertex(pos: SIMD3<Float>(50, 0, 50), materialId: 16)
        ]
        let waterData = waterVerts.withUnsafeBytes { Data($0) }
        let waterTile = EndureWaterTilePayload(
            key: "water-0",
            originLat: lat,
            originLng: lng,
            vertices: waterData,
            indices: Data(),
            bodyTypes: ["lake"],
            isDynamic: false,
            revision: 1
        )

        // 1) Prop beats building, water, scene model, and ground
        let hit1 = EndurePickMath.pick(
            viewPoint: centerPoint,
            viewportSize: viewport,
            frameState: frameState,
            instancedBatches: ["trees": propBatch],
            buildingTiles: [buildingTile.key: buildingTile],
            waterTiles: [waterTile.key: waterTile],
            elevationSampler: { _, _ in 42.0 },
            sceneModelHitTester: { _, _ in (id: 7, coordinate: GeoCoordinate(latitude: lat, longitude: lng)) }
        )
        if case let .prop(batchKey, assetId, instanceId, _, _, _) = hit1 {
            XCTAssertEqual(batchKey, "trees")
            XCTAssertEqual(assetId, "oak")
            XCTAssertEqual(instanceId, "tree-42")
        } else {
            XCTFail("Expected prop hit first, got \(String(describing: hit1))")
        }

        // 2) Building beats water, scene model, and ground
        let hit2 = EndurePickMath.pick(
            viewPoint: centerPoint,
            viewportSize: viewport,
            frameState: frameState,
            instancedBatches: [:],
            buildingTiles: [buildingTile.key: buildingTile],
            waterTiles: [waterTile.key: waterTile],
            elevationSampler: { _, _ in 42.0 },
            sceneModelHitTester: { _, _ in (id: 7, coordinate: GeoCoordinate(latitude: lat, longitude: lng)) }
        )
        if case let .proceduralBuilding(tileKey, osmId, seed, _, _, _, modelId, landmarkSlug) = hit2 {
            XCTAssertEqual(tileKey, "15/5270/12708")
            XCTAssertEqual(osmId, 987654)
            XCTAssertEqual(seed, 0.42, accuracy: 1e-5)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected proceduralBuilding hit, got \(String(describing: hit2))")
        }

        // 3) Water beats scene model and ground
        let hit3 = EndurePickMath.pick(
            viewPoint: centerPoint,
            viewportSize: viewport,
            frameState: frameState,
            instancedBatches: [:],
            buildingTiles: [:],
            waterTiles: [waterTile.key: waterTile],
            elevationSampler: { _, _ in 42.0 },
            sceneModelHitTester: { _, _ in (id: 7, coordinate: GeoCoordinate(latitude: lat, longitude: lng)) }
        )
        if case let .water(tileKey, bodyTypes, _, _, _) = hit3 {
            XCTAssertEqual(tileKey, "water-0")
            XCTAssertEqual(bodyTypes, ["lake"])
        } else {
            XCTFail("Expected water hit, got \(String(describing: hit3))")
        }

        // 4) Scene model beats ground
        let hit4 = EndurePickMath.pick(
            viewPoint: centerPoint,
            viewportSize: viewport,
            frameState: frameState,
            instancedBatches: [:],
            buildingTiles: [:],
            waterTiles: [:],
            elevationSampler: { _, _ in 42.0 },
            sceneModelHitTester: { _, _ in (id: 7, coordinate: GeoCoordinate(latitude: lat, longitude: lng)) }
        )
        if case let .sceneModel(id, _, _) = hit4 {
            XCTAssertEqual(id, 7)
        } else {
            XCTFail("Expected sceneModel hit, got \(String(describing: hit4))")
        }

        // 5) Ground fallback returns sampled elevation
        let hit5 = EndurePickMath.pick(
            viewPoint: centerPoint,
            viewportSize: viewport,
            frameState: frameState,
            instancedBatches: [:],
            buildingTiles: [:],
            waterTiles: [:],
            elevationSampler: { _, _ in 42.5 },
            sceneModelHitTester: nil
        )
        if case let .ground(hitLat, hitLng, elev) = hit5 {
            XCTAssertEqual(hitLat, lat, accuracy: 1e-3)
            XCTAssertEqual(hitLng, lng, accuracy: 1e-3)
            XCTAssertEqual(elev, 42.5, accuracy: 1e-4)
        } else {
            XCTFail("Expected ground hit, got \(String(describing: hit5))")
        }
    }

    // MARK: - 5. Offscreen Metal GPU Render Verification (All Endure Pipelines)

    func testOffscreenMetalRenderAllEndureWorldSubsystems() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)

        let width = 128
        let height = 128

        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                                                                 width: width,
                                                                 height: height,
                                                                 mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .mapDepthStencil,
                                                                 width: width,
                                                                 height: height,
                                                                 mipmapped: false)
        depthDesc.usage = [.renderTarget, .shaderRead]
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        // Build a synthetic facade atlas where alpha = 255 (glass) everywhere so night windows light up
        let glassAtlas = EndureSharedResources.makeSolidRGBA8Texture(
            device: device,
            rgba: [120, 150, 190, 255],
            label: "TestGlassAtlas"
        )
        let paletteTex = EndureSharedResources.makeSolidRGBA8Texture(
            device: device,
            rgba: [210, 195, 175, 255],
            label: "TestPalette"
        )

        // Z-up top-down ortho mapping world x,y in [-10, 10], z in [-10, 10] -> clip [-1, 1] x [-1, 1] x [0, 1]
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(0.1, 0, 0, 0),
            SIMD4<Float>(0, 0.1, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(0, 0, 0.5, 1)
        ))
        var bldgCam = EndureBuildingCamera(
            projectionView: ortho,
            cameraPos: SIMD4<Float>(0, 0, 20, 1),
            lightProjectionView: ortho
        )
        var bldgTile = EndureBuildingTile(
            model: matrix_identity_float4x4,
            originAndScale: SIMD4<Float>(0, 0, 0, 1)
        )
        var waterCam = EndureWaterCamera(
            projectionView: ortho,
            cameraPos: SIMD4<Float>(0, 0, 20, 1)
        )
        var waterTile = EndureWaterTile(
            model: matrix_identity_float4x4,
            originMetres: SIMD4<Float>(0, 0, 1, 0)
        )
        // Night environment so lit windows, instanced night glow, and pool lamps are all exercised
        var env = EndureEnvironmentSettings(
            sunDirection: SIMD3<Float>(0.3, 0.6, 0.7),
            nightFactor: 1.0,
            sunColor: SIMD3<Float>(0.9, 0.85, 0.8),
            duskFactor: 0.2,
            ambientColor: SIMD3<Float>(0.25, 0.30, 0.42),
            localHour: 21.0,
            fogNearMeters: 500,
            fogFarMeters: 2500,
            snowDepthMeters: 0.15,
            wetness: 0.5,
            bloomStrength: 0.45,
            ssaoStrength: 0.35,
            lightningFlash: 0.4,
            iceCover: 0.3,
            windSpeedMps: 6.0,
            swellHeightMeters: 1.2,
            rainIntensity: 0.8,
            cloudCover: 0.7
        ).makeUniforms(frameTimeSeconds: 2.5)

        // 1) Procedural building quad (Z-up): bottom half = basement band (wallUv.y < 0), top half = lit night facade
        let bldgVerts: [EndureBuildingVertex] = [
            // Basement quad (x in [-8, -2], y in [-8, 0], z = 1) -> wallUv.y = -2.0 (basement band)
            EndureBuildingVertex(pos: SIMD3<Float>(-8, -8, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(1, -2.0), seedFacade: SIMD4<Float>(0.13, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-2, -8, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(7, -2.0), seedFacade: SIMD4<Float>(0.13, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-2,  0, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(7, -0.1), seedFacade: SIMD4<Float>(0.13, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-8,  0, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(1, -0.1), seedFacade: SIMD4<Float>(0.13, 1, 3.0, 0)),
            // Upper lit wall quad (x in [-8, -2], y in [0, 8], z = 1) -> wallUv.y in [1..10]
            EndureBuildingVertex(pos: SIMD3<Float>(-8,  0, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(0, 1.0), seedFacade: SIMD4<Float>(0.99, 2, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-2,  0, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(12, 1.0), seedFacade: SIMD4<Float>(0.99, 2, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-2,  8, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(12, 10.0), seedFacade: SIMD4<Float>(0.99, 2, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-8,  8, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(0, 10.0), seedFacade: SIMD4<Float>(0.99, 2, 3.0, 0))
        ]
        let bldgIndices: [UInt32] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
        let bldgVB = try XCTUnwrap(device.makeBuffer(bytes: bldgVerts, length: bldgVerts.count * MemoryLayout<EndureBuildingVertex>.stride))
        let bldgIB = try XCTUnwrap(device.makeBuffer(bytes: bldgIndices, length: bldgIndices.count * MemoryLayout<UInt32>.stride))

        // 2) Instanced night-lit kit prop in top-right quadrant (x in [2, 8], y in [2, 8], z = 1)
        let propVerts: [EndureInstancedVertex] = [
            EndureInstancedVertex(pos: SIMD3<Float>(-3, -3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0, 0), windFlex: 0.4),
            EndureInstancedVertex(pos: SIMD3<Float>( 3, -3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(1, 0), windFlex: 0.4),
            EndureInstancedVertex(pos: SIMD3<Float>( 3,  3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(1, 1), windFlex: 0.8),
            EndureInstancedVertex(pos: SIMD3<Float>(-3,  3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0, 1), windFlex: 0.8)
        ]
        let propIndices: [UInt32] = [0, 1, 2, 0, 2, 3]
        var mirroredModel = matrix_identity_float4x4
        mirroredModel.columns.0.x = -1.0 // mirrored instance (det < 0)
        mirroredModel.columns.3 = SIMD4<Float>(5, 5, 1, 1)
        let instRecs = [EndureInstanceRecord(model: mirroredModel,
                                             tint: SIMD3<Float>(1, 1, 1),
                                             flags: EndureInstanceRecord.flagNightLit | EndureInstanceRecord.flagMirrored | EndureInstanceRecord.flagWindEnabled)]
        let propVB = try XCTUnwrap(device.makeBuffer(bytes: propVerts, length: propVerts.count * MemoryLayout<EndureInstancedVertex>.stride))
        let propIB = try XCTUnwrap(device.makeBuffer(bytes: propIndices, length: propIndices.count * MemoryLayout<UInt32>.stride))
        let instBuf = try XCTUnwrap(device.makeBuffer(bytes: instRecs, length: MemoryLayout<EndureInstanceRecord>.stride))

        // 3) Water quad (pool materialId = 17) in bottom-right quadrant (x in [2, 8], y in [-8, -2], z = 1)
        let waterVerts: [EndureWaterVertex] = [
            EndureWaterVertex(pos: SIMD3<Float>(2, -8, 1), normal: SIMD3<Float>(0, 0, 1), materialId: 17),
            EndureWaterVertex(pos: SIMD3<Float>(8, -8, 1), normal: SIMD3<Float>(0, 0, 1), materialId: 17),
            EndureWaterVertex(pos: SIMD3<Float>(8, -2, 1), normal: SIMD3<Float>(0, 0, 1), materialId: 17),
            EndureWaterVertex(pos: SIMD3<Float>(2, -2, 1), normal: SIMD3<Float>(0, 0, 1), materialId: 17)
        ]
        let waterVB = try XCTUnwrap(device.makeBuffer(bytes: waterVerts, length: waterVerts.count * MemoryLayout<EndureWaterVertex>.stride))
        let waterIB = try XCTUnwrap(device.makeBuffer(bytes: propIndices, length: propIndices.count * MemoryLayout<UInt32>.stride))

        // 4) Draped route ribbon across center (x in [-1, 1], y in [-9, 9], z = 2)
        let routeVerts: [EndureRouteVertex] = [
            EndureRouteVertex(pos: SIMD3<Float>(-1, -9, 2), uv: SIMD2<Float>(-1, 0), color: SIMD4<Float>(0.2, 0.7, 1.0, 1)),
            EndureRouteVertex(pos: SIMD3<Float>( 1, -9, 2), uv: SIMD2<Float>( 1, 0), color: SIMD4<Float>(0.2, 0.7, 1.0, 1)),
            EndureRouteVertex(pos: SIMD3<Float>( 1,  9, 2), uv: SIMD2<Float>( 1, 1), color: SIMD4<Float>(0.2, 0.7, 1.0, 1)),
            EndureRouteVertex(pos: SIMD3<Float>(-1,  9, 2), uv: SIMD2<Float>(-1, 1), color: SIMD4<Float>(0.2, 0.7, 1.0, 1))
        ]
        let routeVB = try XCTUnwrap(device.makeBuffer(bytes: routeVerts, length: routeVerts.count * MemoryLayout<EndureRouteVertex>.stride))
        var overlayCam = EndureOverlayCamera(
            projectionView: ortho,
            cameraPos: SIMD4<Float>(0, 0, 20, 1),
            overlayParams: SIMD4<Float>(0.6, 8.0, 1.0, 1.0)
        )

        // 5) Weather camera (rain particles + cloud dome + lightning) in flat Z-up world
        var weatherCam = EndureWeatherCamera(
            projectionView: ortho,
            cameraPos: SIMD4<Float>(0, 0, 20, 1),
            cameraRight: SIMD4<Float>(1, 0, 0, 1),
            cameraUp: SIMD4<Float>(0, 1, 0, 0),
            weatherParams: SIMD4<Float>(0, 0.85, 1800, 0.9)
        )
        let boltVerts = [
            EndureLightningVertex(px: -4, py: 9, pz: 2, intensity: 1.0),
            EndureLightningVertex(px:  4, py: -9, pz: 2, intensity: 1.0)
        ]
        let boltVB = try XCTUnwrap(device.makeBuffer(bytes: boltVerts, length: boltVerts.count * MemoryLayout<EndureLightningVertex>.stride))

        // Encode World Pass
        let cmdBuf = try XCTUnwrap(queue.makeCommandBuffer())
        let worldPass = MTLRenderPassDescriptor()
        worldPass.colorAttachments[0].texture = colorTex
        worldPass.colorAttachments[0].loadAction = .clear
        worldPass.colorAttachments[0].storeAction = .store
        worldPass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        worldPass.depthAttachment.texture = depthTex
        worldPass.depthAttachment.loadAction = .clear
        worldPass.depthAttachment.storeAction = .store
        worldPass.depthAttachment.clearDepth = 1.0
        worldPass.stencilAttachment.texture = depthTex
        worldPass.stencilAttachment.loadAction = .clear
        worldPass.stencilAttachment.storeAction = .dontCare
        worldPass.stencilAttachment.clearStencil = 0

        let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: passOrWorld(worldPass)))
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)

        // Draw procedural building (basement + upper facade)
        var disabledBldgRelief = EndureBuildingReliefUniforms.disabled
        var liftBufSize = UInt32(resources.fallbackBuildingLiftBuffer.length)
        enc.setRenderPipelineState(resources.buildingPipeline)
        enc.setVertexBuffer(bldgVB, offset: 0, index: 0)
        enc.setVertexBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
        enc.setVertexBytes(&bldgTile, length: MemoryLayout<EndureBuildingTile>.stride, index: 3)
        enc.setVertexBuffer(resources.fallbackBuildingLiftBuffer, offset: 0, index: 4)
        enc.setVertexBytes(&disabledBldgRelief, length: MemoryLayout<EndureBuildingReliefUniforms>.stride, index: 5)
        enc.setVertexBytes(&liftBufSize, length: MemoryLayout<UInt32>.stride, index: 6)
        enc.setFragmentBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.setFragmentTexture(paletteTex, index: 0)
        enc.setFragmentTexture(glassAtlas, index: 1)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: bldgIndices.count, indexType: .uint32, indexBuffer: bldgIB, indexBufferOffset: 0)

        // Draw instanced night-lit kit prop
        var instBufSize = UInt32(instBuf.length)
        enc.setRenderPipelineState(resources.instancedPipeline)
        enc.setVertexBuffer(propVB, offset: 0, index: 0)
        enc.setVertexBytes(&bldgCam, length: MemoryLayout<EndureKitCamera>.stride, index: 2)
        enc.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
        enc.setVertexBuffer(instBuf, offset: 0, index: 4)
        enc.setVertexBytes(&instBufSize, length: MemoryLayout<UInt32>.stride, index: 5)
        enc.setFragmentBytes(&bldgCam, length: MemoryLayout<EndureKitCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.setFragmentTexture(resources.fallbackWhiteTexture, index: 0)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: propIndices.count, indexType: .uint32, indexBuffer: propIB, indexBufferOffset: 0, instanceCount: 1)

        // Draw water quad
        var disabledWaterRelief = EndureWaterReliefUniforms.disabled
        enc.setDepthStencilState(resources.depthReadOnlyState)
        enc.setRenderPipelineState(resources.waterPipeline)
        enc.setVertexBuffer(waterVB, offset: 0, index: 0)
        enc.setVertexBytes(&waterCam, length: MemoryLayout<EndureWaterCamera>.stride, index: 2)
        enc.setVertexBytes(&waterTile, length: MemoryLayout<EndureWaterTile>.stride, index: 3)
        enc.setVertexBytes(&disabledWaterRelief, length: MemoryLayout<EndureWaterReliefUniforms>.stride, index: 4)
        enc.setVertexTexture(resources.fallbackReliefTexture, index: 0)
        enc.setFragmentBytes(&waterCam, length: MemoryLayout<EndureWaterCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: propIndices.count, indexType: .uint32, indexBuffer: waterIB, indexBufferOffset: 0)

        // Draw draped route
        enc.setRenderPipelineState(resources.routePipeline)
        enc.setVertexBuffer(routeVB, offset: 0, index: 0)
        enc.setVertexBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 2)
        enc.setFragmentBytes(&overlayCam, length: MemoryLayout<EndureOverlayCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: propIndices.count, indexType: .uint32, indexBuffer: waterIB, indexBufferOffset: 0)

        // Draw weather cloud dome + precip particles + lightning
        enc.setRenderPipelineState(resources.cloudsPipeline)
        enc.setVertexBuffer(resources.cloudDomeVertexBuffer, offset: 0, index: 0)
        enc.setVertexBytes(&weatherCam, length: MemoryLayout<EndureWeatherCamera>.stride, index: 2)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 0)
        enc.drawIndexedPrimitives(type: .triangle,
                                  indexCount: resources.cloudDomeIndexCount,
                                  indexType: .uint16,
                                  indexBuffer: resources.cloudDomeIndexBuffer,
                                  indexBufferOffset: 0)

        enc.setRenderPipelineState(resources.precipPipeline)
        enc.setVertexBytes(&weatherCam, length: MemoryLayout<EndureWeatherCamera>.stride, index: 2)
        enc.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: 3600)

        enc.setRenderPipelineState(resources.lightningPipeline)
        enc.setVertexBuffer(boltVB, offset: 0, index: 0)
        enc.setVertexBytes(&weatherCam, length: MemoryLayout<EndureWeatherCamera>.stride, index: 2)
        enc.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
        enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: boltVerts.count)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        XCTAssertNil(cmdBuf.error, "Offscreen Endure Metal pass must complete with zero GPU errors")

        // Read back rendered BGRA pixels and verify every quadrant rendered non-zero pixels
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels,
                          bytesPerRow: width * 4,
                          from: MTLRegionMake2D(0, 0, width, height),
                          mipmapLevel: 0)

        func regionBrightness(xRange: Range<Int>, yRange: Range<Int>) -> Int {
            var sum = 0
            for y in yRange {
                for x in xRange {
                    let o = (y * width + x) * 4
                    sum += Int(pixels[o]) + Int(pixels[o + 1]) + Int(pixels[o + 2])
                }
            }
            return sum
        }

        // Top-left (y 15..55, x 15..45): lit night building facade
        let upperFacadeSum = regionBrightness(xRange: 16..<46, yRange: 16..<56)
        // Bottom-left (y 72..112, x 16..46): darkened basement band (wallUv.y < 0, zero windows)
        let basementSum = regionBrightness(xRange: 16..<46, yRange: 72..<112)
        // Top-right (y 16..46, x 80..110): night-lit instanced kit prop
        let instancedPropSum = regionBrightness(xRange: 80..<110, yRange: 16..<46)
        // Bottom-right (y 80..110, x 80..110): pool water + caustics
        let waterSum = regionBrightness(xRange: 80..<110, yRange: 80..<110)
        // Center strip (y 20..108, x 60..68): draped 3D route ribbon
        let routeSum = regionBrightness(xRange: 60..<68, yRange: 20..<108)

        XCTAssertGreaterThan(basementSum, 0, "Basement band must render non-zero stone pixels")
        XCTAssertGreaterThan(upperFacadeSum, 0, "Building facade must render non-zero pixels")
        XCTAssertGreaterThan(instancedPropSum, 0, "Night-lit instanced kit prop must render non-zero pixels")
        XCTAssertGreaterThan(waterSum, 0, "Pool water quad must render non-zero pixels")
        XCTAssertGreaterThan(routeSum, 0, "Draped route ribbon must render non-zero pixels")
    }

    private func passOrWorld(_ pass: MTLRenderPassDescriptor) -> MTLRenderPassDescriptor { pass }

    // MARK: - 6. Geometry Builder Unit Tests

    func testDrapedRouteAndOverlayVolumeBuilders() {
        let route = EndureDrapedRoute(
            id: "r1",
            points: [
                EndureDrapedRoutePoint(latitude: 37.420, longitude: -122.084),
                EndureDrapedRoutePoint(latitude: 37.421, longitude: -122.083),
                EndureDrapedRoutePoint(latitude: 37.422, longitude: -122.084)
            ],
            widthMeters: 10
        )
        let builtRoute = EndureGeometryBuilders.buildDrapedRouteMesh(route: route) { _, _ in 120.0 }
        XCTAssertNotNil(builtRoute)
        XCTAssertEqual(builtRoute?.vertices.count, 6)
        XCTAssertEqual(builtRoute?.indices.count, 12)
        // Z-up: terrain elevation (120m) + default offset (0.45m) is stored in pz
        XCTAssertEqual(builtRoute?.vertices.first?.pz ?? 0, 120.45, accuracy: 0.01)

        let volumes: [EndureOverlayVolume] = [
            EndureOverlayVolume(id: "fire", latitude: 37.42, longitude: -122.08, kind: .wildfireHotspot(frp: 4.0), color: SIMD4<Float>(1, 0.3, 0.05, 0.9)),
            EndureOverlayVolume(id: "perim", latitude: 37.42, longitude: -122.08, kind: .firePerimeter(radiusMeters: 200), color: SIMD4<Float>(1, 0.2, 0.0, 0.6)),
            EndureOverlayVolume(id: "aqi", latitude: 37.421, longitude: -122.08, kind: .aqiColumn(aqi: 150, heightMeters: 90), color: SIMD4<Float>(0.9, 0.2, 0.2, 0.7)),
            EndureOverlayVolume(id: "smoke", latitude: 37.422, longitude: -122.08, kind: .smokePlume(heightMeters: 250, radiusMeters: 60), color: SIMD4<Float>(0.4, 0.4, 0.42, 0.5))
        ]
        let builtVol = EndureGeometryBuilders.buildOverlayVolumesMesh(volumes: volumes) { _, _ in 50.0 }
        XCTAssertNotNil(builtVol)
        XCTAssertGreaterThan(builtVol?.vertices.count ?? 0, 100)
        // Z-up: wildfire hotspot with frp=4.0 must reach 50 + 4*50 = 250m height (or smoke plume 50+250=300m) in pz
        let maxZ = builtVol?.vertices.map(\.pz).max() ?? 0
        XCTAssertGreaterThanOrEqual(maxZ, 250.0)
        XCTAssertEqual(builtVol?.vertices.first?.heightFrac ?? -1, 0.0, accuracy: 1e-5)
        XCTAssertEqual(builtVol?.vertices.dropFirst().first?.heightFrac ?? -1, 1.0, accuracy: 1e-5)
    }

    // MARK: - 7. Tree-Pattern Kit Tiles: Shader Compilation, Single-Buffer Packing, Palette Deduplication & Separate Budgets

    func testKitTilesShaderPipelinesAndOffscreenNightGlowRender() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Verify all Naga-generated endure_kit_tiles entry points compiled into default.metallib
        let functionNames = Set(library.functionNames)
        XCTAssertTrue(functionNames.contains("endure_kit_tiles_vs_shadow"))
        XCTAssertTrue(functionNames.contains("endure_kit_tiles_vs_main"))
        XCTAssertTrue(functionNames.contains("endure_kit_tiles_fs_main"))
        XCTAssertTrue(functionNames.contains("endure_kit_tiles_night_fs_main"))

        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        XCTAssertEqual(resources.fallbackKitPaletteTexture.pixelFormat, .rgba8Unorm_srgb)

        // Single-buffer packing: left quad = std masonry, right quad = night-lit windows
        let verts: [EndureKitVertex] = [
            // Standard masonry quad (x in [-8, -1], y in [-4, 4], z = 0)
            EndureKitVertex(pos: SIMD3<Float>(-8, -4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>(-1, -4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>(-1,  4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>(-8,  4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            // Night-lit window quad (x in [1, 8], y in [-4, 4], z = 0)
            EndureKitVertex(pos: SIMD3<Float>( 1, -4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 8, -4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 8,  4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 1,  4, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5))
        ]
        let stdIndices: [UInt32] = [0, 1, 2, 0, 2, 3]
        let nightIndices: [UInt32] = [4, 5, 6, 4, 6, 7]

        let packed = try XCTUnwrap(EndureKitModuleBufferLayout.makeBuffer(
            device: device,
            label: "TestSingleKitModule",
            vertices: verts,
            stdIndices: stdIndices,
            nightIndices: nightIndices
        ))
        XCTAssertEqual(packed.layout.vertexOffset, 0)
        XCTAssertEqual(packed.layout.stdIndexOffset % 256, 0)
        XCTAssertEqual(packed.layout.nightIndexOffset % 256, 0)
        XCTAssertEqual(packed.layout.stdIndexCount, 6)
        XCTAssertEqual(packed.layout.nightIndexCount, 6)
        XCTAssertGreaterThanOrEqual(packed.buffer.length, packed.layout.totalBytes)

        // Mirrored instance (det < 0 on X) to verify cofactor * detSign normal handling + double-sided rendering
        var mirrored = matrix_identity_float4x4
        mirrored.columns.0.x = -1.0
        let instances = [EndureKitTileInstance(zUpMatrix: mirrored, flags: 0, seed: 0.25)]
        let instBuf = try XCTUnwrap(device.makeBuffer(
            bytes: instances,
            length: MemoryLayout<EndureKitTileInstance>.stride,
            options: .storageModeShared
        ))

        let srgbPalette = try XCTUnwrap(EndureSharedResources.makeSRGBRGBA8Texture(
            device: device,
            data: Data([140, 130, 120, 255]),
            width: 1,
            height: 1,
            label: "TestKitPalette"
        ))
        XCTAssertEqual(srgbPalette.pixelFormat, .rgba8Unorm_srgb)

        let width = 128
        let height = 128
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
        var bldgCam = EndureBuildingCamera(projectionView: ortho, cameraPos: SIMD4<Float>(0, 0, 10, 1))
        var tileUniform = EndureKitTileUniform(model: matrix_identity_float4x4, originAndScale: SIMD4<Float>(0, 0, 0, 1))
        var env = EndureEnvironmentSettings(
            sunDirection: SIMD3<Float>(0.3, 0.6, 0.5),
            nightFactor: 1.0,
            sunColor: SIMD3<Float>(0.1, 0.1, 0.15),
            ambientColor: SIMD3<Float>(0.12, 0.16, 0.24)
        ).makeUniforms(frameTimeSeconds: 0)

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
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        var disabledKitRelief = EndureKitReliefUniforms.disabled
        enc.setVertexBuffer(packed.buffer, offset: packed.layout.vertexOffset, index: 0)
        enc.setVertexBuffer(instBuf, offset: 0, index: 1)
        enc.setVertexBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
        enc.setVertexBytes(&tileUniform, length: MemoryLayout<EndureKitTileUniform>.stride, index: 3)
        enc.setVertexBytes(&disabledKitRelief, length: MemoryLayout<EndureKitReliefUniforms>.stride, index: 4)
        enc.setVertexTexture(resources.fallbackReliefTexture, index: 0)
        let shadowFallback = FallbackDepthTexture.make(device: device, pixelFormat: .depth32Float, arrayLength: 2, label: "TestKitNightShadowFallback")
        var disabledShadow = EndureShadowUniform.disabled
        enc.setFragmentBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.setFragmentBytes(&disabledShadow, length: MemoryLayout<EndureShadowUniform>.stride, index: 2)
        enc.setFragmentTexture(shadowFallback, index: 0)
        enc.setFragmentTexture(srgbPalette, index: 1)

        // Draw std indices with endure_kit_tiles_fs_main, then night indices with endure_kit_tiles_night_fs_main
        // from the SAME per-tile instance buffer (zero instance duplication).
        enc.setRenderPipelineState(resources.kitTilePipeline)
        enc.drawIndexedPrimitives(type: .triangle,
                                  indexCount: packed.layout.stdIndexCount,
                                  indexType: .uint32,
                                  indexBuffer: packed.buffer,
                                  indexBufferOffset: packed.layout.stdIndexOffset,
                                  instanceCount: 1)

        enc.setRenderPipelineState(resources.kitTileNightPipeline)
        enc.drawIndexedPrimitives(type: .triangle,
                                  indexCount: packed.layout.nightIndexCount,
                                  indexType: .uint32,
                                  indexBuffer: packed.buffer,
                                  indexBufferOffset: packed.layout.nightIndexOffset,
                                  instanceCount: 1)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)

        func regionRGBStats(xRange: Range<Int>, yRange: Range<Int>) -> (sum: Int, minPixel: Int, maxPixel: Int, count: Int) {
            var sum = 0
            var minPixel = Int.max
            var maxPixel = 0
            var count = 0
            for y in yRange {
                for x in xRange {
                    let o = (y * width + x) * 4
                    let rgb = Int(pixels[o]) + Int(pixels[o + 1]) + Int(pixels[o + 2])
                    sum += rgb
                    minPixel = min(minPixel, rgb)
                    maxPixel = max(maxPixel, rgb)
                    count += 1
                }
            }
            return (sum, minPixel, maxPixel, count)
        }

        // Because mirrored flips X: std quad (-8..-1) lands on right (x in 72..112),
        // night quad (1..8) lands on left (x in 16..56).
        let nightLit = regionRGBStats(xRange: 18..<54, yRange: 44..<84)
        let stdWall = regionRGBStats(xRange: 74..<110, yRange: 44..<84)
        let avgStdPixel = stdWall.sum / max(stdWall.count, 1)

        XCTAssertGreaterThan(stdWall.sum, 0, "Moonlit night wall floor must keep standard kit masonry visible")
        XCTAssertGreaterThan(nightLit.maxPixel, stdWall.maxPixel, "endure_kit_tiles_night_fs_main must include lit interior window cells brighter than unlit masonry")
        XCTAssertGreaterThan(nightLit.maxPixel, avgStdPixel * 2, "Lit window cells must emit bright interior night glow at uNight=1.0")
        XCTAssertLessThan(nightLit.minPixel, avgStdPixel, "Unlit night window glass (srgb_to_linear 0.08,0.10,0.15) must be darker than moonlit stone masonry")
        XCTAssertLessThan(nightLit.minPixel * 3, nightLit.maxPixel * 2, "Per-window grid must mix lit windows with darker unlit glass instead of flat solid yellow")
    }

    func testInstancedShaderMoonlitNightFloorKeepsTreesLegible() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)

        let srgbLeafTex = try XCTUnwrap(EndureSharedResources.makeSRGBRGBA8Texture(
            device: device,
            data: Data([64, 140, 56, 255]),
            width: 1,
            height: 1,
            label: "TestTreeLeafSRGB"
        ))
        XCTAssertEqual(srgbLeafTex.pixelFormat, .rgba8Unorm_srgb)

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

        let verts: [EndureInstancedVertex] = [
            EndureInstancedVertex(pos: SIMD3<Float>(-5, -5, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0, 0), windFlex: 0),
            EndureInstancedVertex(pos: SIMD3<Float>( 5, -5, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(1, 0), windFlex: 0),
            EndureInstancedVertex(pos: SIMD3<Float>( 5,  5, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(1, 1), windFlex: 0),
            EndureInstancedVertex(pos: SIMD3<Float>(-5,  5, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0, 1), windFlex: 0)
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        let records = [EndureInstanceRecord(model: matrix_identity_float4x4,
                                            tint: SIMD3<Float>(1, 1, 1),
                                            flags: 0)]

        let vb = try XCTUnwrap(device.makeBuffer(bytes: verts, length: verts.count * MemoryLayout<EndureInstancedVertex>.stride))
        let ib = try XCTUnwrap(device.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<UInt32>.stride))
        let instBuf = try XCTUnwrap(device.makeBuffer(bytes: records, length: MemoryLayout<EndureInstanceRecord>.stride))

        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(0.2, 0, 0, 0),
            SIMD4<Float>(0, 0.2, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(0, 0, 0.5, 1)
        ))
        var kitCam = EndureKitCamera(
            projectionView: ortho,
            cameraPos: SIMD4<Float>(0, 0, 20, 1)
        )
        // Pitch-dark night environment (zero sun, near-zero ambient) to verify moonlit nightFill floor.
        var env = EndureEnvironmentSettings(
            sunDirection: SIMD3<Float>(0.0, -0.5, 0.86),
            nightFactor: 1.0,
            sunColor: SIMD3<Float>(0.0, 0.0, 0.0),
            ambientColor: SIMD3<Float>(0.01, 0.015, 0.025),
            localHour: 23.0
        ).makeUniforms(frameTimeSeconds: 0)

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

        var instBufSize = UInt32(instBuf.length)
        let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: pass))
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        enc.setRenderPipelineState(resources.instancedPipeline)
        enc.setVertexBuffer(vb, offset: 0, index: 0)
        enc.setVertexBytes(&kitCam, length: MemoryLayout<EndureKitCamera>.stride, index: 2)
        enc.setVertexBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 3)
        enc.setVertexBuffer(instBuf, offset: 0, index: 4)
        enc.setVertexBytes(&instBufSize, length: MemoryLayout<UInt32>.stride, index: 5)
        let shadowFallback = FallbackDepthTexture.make(device: device, pixelFormat: .depth32Float, arrayLength: 2, label: "TestTreeShadowFallback")
        var disabledShadow = EndureShadowUniform.disabled
        enc.setFragmentBytes(&kitCam, length: MemoryLayout<EndureKitCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.setFragmentBytes(&disabledShadow, length: MemoryLayout<EndureShadowUniform>.stride, index: 2)
        enc.setFragmentTexture(shadowFallback, index: 0)
        enc.setFragmentTexture(srgbLeafTex, index: 1)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: indices.count, indexType: .uint32, indexBuffer: ib, indexBufferOffset: 0, instanceCount: 1)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        let center = (32 * width + 32) * 4
        // bgra8Unorm: B, G, R, A
        let b = Int(pixels[center])
        let g = Int(pixels[center + 1])
        let r = Int(pixels[center + 2])
        XCTAssertGreaterThan(g, 45, "Moonlit nightFill floor + linearToSRGB must keep tree foliage richly legible at night (not pitch black)")
        XCTAssertGreaterThan(g, r, "Green foliage must preserve its green hue under moonlit nightTint")
        XCTAssertGreaterThan(b, r, "Moonlit nightFill/nightTint must retain cool moonlight blue lift")
    }

    @MainActor
    func testKitSharedPaletteDeduplicationSingleBufferAndSeparateBudgets() throws {
        let device = try MetalTestEnvironment.requireDevice()
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestBudgetShadowFallback")
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))

        final class DirectControllerSource: EndureRenderSource, @unchecked Sendable {
            let controller: ImmersiveMapEndureController
            init(_ controller: ImmersiveMapEndureController) { self.controller = controller }
            func currentEndureSnapshot() -> EndureWorldSnapshot? { controller.snapshot() }
            func reportGpuMemoryBytes(_ bytes: Int) { controller.updateGpuMemoryBytes(bytes) }
            func reportGpuStats(_ stats: EndureGpuStats) { controller.updateGpuStats(stats) }
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) { controller.evictKitModules(evicted) }
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func requestOverlayFrame() {}
        }

        let controller = ImmersiveMapEndureController()
        let source = DirectControllerSource(controller)
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: depthDisabled,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        // 1. Upload one procedural building tile + one water tile.
        let bldgVerts = [EndureBuildingVertex](repeating: EndureBuildingVertex(
            pos: SIMD3<Float>(0, 0, 0),
            normal: SIMD3<Float>(0, 1, 0),
            uv: .zero,
            wallUv: .zero,
            seedFacade: .zero
        ), count: 32)
        let bldgIdx: [UInt32] = [0, 1, 2]
        controller.upsertProceduralBuildingTile(
            key: "15/100/200",
            tileZ: 15,
            tileX: 100,
            tileY: 200,
            tileLat: 37.42,
            tileLng: -122.08,
            vertices: bldgVerts.withUnsafeBufferPointer { Data(buffer: $0) },
            opaqueIndices: bldgIdx.withUnsafeBufferPointer { Data(buffer: $0) },
            contactIndices: Data(),
            buildingPickSpans: []
        )
        let waterVerts = [EndureWaterVertex](repeating: EndureWaterVertex(pos: .zero), count: 16)
        controller.upsertGroundWaterTile(
            key: "15/100/200",
            tileLat: 37.42,
            tileLng: -122.08,
            vertices: waterVerts.withUnsafeBufferPointer { Data(buffer: $0) },
            indices: bldgIdx.withUnsafeBufferPointer { Data(buffer: $0) },
            bodyTypes: ["lake"]
        )

        let baselineStats = subsystem.syncSnapshotForTesting(controller.snapshot())
        let baselineBuildingWaterBytes = baselineStats.buildingAndWaterGpuBytes
        XCTAssertGreaterThan(baselineBuildingWaterBytes, 0)
        XCTAssertEqual(baselineStats.kitPaletteCount, 0)
        XCTAssertEqual(baselineStats.kitModuleCount, 0)

        // 2. Upload ONE shared 64x64 pack palette and register 5 kit modules referencing it.
        let paletteBytes = Data(repeating: 200, count: 64 * 64 * 4)
        controller.setKitPalette(id: "default", rgba: paletteBytes, width: 64, height: 64)

        let sampleVerts = [EndureKitVertex](repeating: EndureKitVertex(
            pos: SIMD3<Float>(1, 2, 3),
            normal: SIMD3<Float>(0, 0, 1),
            uv: SIMD2<Float>(0.5, 0.5)
        ), count: 40) // 40 * 32 = 1280B -> stdIndexOffset = 1280 (multiple of 256)
        let sampleStd: [UInt32] = [0, 1, 2, 0, 2, 3]
        let sampleNight: [UInt32] = [4, 5, 6]

        for i in 0..<5 {
            let key = "packA/mod_\(i)"
            XCTAssertFalse(controller.hasKitModule(key: key))
            controller.registerKitModule(
                key: key,
                paletteId: "default",
                vertices: sampleVerts,
                stdIndices: sampleStd,
                nightIndices: sampleNight
            )
            XCTAssertTrue(controller.hasKitModule(key: key))
        }

        // Upload ONE tile referencing only mod_0 and mod_1 (mod_2..mod_4 are unreferenced).
        let inst = EndureKitTileInstance(zUpMatrix: matrix_identity_float4x4, flags: 0, seed: 1)
        controller.upsertKitTileInstances(
            tileKey: "15/100/200",
            tileLat: 37.42,
            tileLng: -122.08,
            instances: [inst, inst, inst],
            ranges: [
                EndureKitTileRange(moduleKey: "packA/mod_0", firstInstance: 0, instanceCount: 2),
                EndureKitTileRange(moduleKey: "packA/mod_1", firstInstance: 2, instanceCount: 1)
            ]
        )

        let afterKitsStats = subsystem.syncSnapshotForTesting(controller.snapshot())

        // Shared palette deduplication: 1 GPU texture for all 5 modules!
        XCTAssertEqual(afterKitsStats.kitPaletteCount, 1)
        XCTAssertEqual(afterKitsStats.kitPaletteBytes, 64 * 64 * 4)
        XCTAssertEqual(subsystem.kitPalettes["default"]?.texture.pixelFormat, .rgba8Unorm_srgb)

        // Single-buffer module packing with 256B aligned index offsets.
        XCTAssertEqual(afterKitsStats.kitModuleCount, 5)
        for i in 0..<5 {
            let mod = try XCTUnwrap(subsystem.kitModules["packA/mod_\(i)"])
            XCTAssertEqual(mod.paletteId, "default")
            XCTAssertEqual(mod.vertexOffset, 0)
            XCTAssertEqual(mod.stdIndexOffset % 256, 0)
            XCTAssertEqual(mod.nightIndexOffset % 256, 0)
            XCTAssertEqual(mod.stdIndexCount, 6)
            XCTAssertEqual(mod.nightIndexCount, 3)
        }

        // Per-tile instance buffer & separate budget accounting.
        XCTAssertEqual(afterKitsStats.kitTileCount, 1)
        XCTAssertEqual(afterKitsStats.kitInstanceCount, 3)
        XCTAssertEqual(afterKitsStats.kitTileInstanceBytes, 3 * 64)
        XCTAssertEqual(afterKitsStats.buildingAndWaterGpuBytes, baselineBuildingWaterBytes,
                       "Kit palettes, modules, and tile instances must NEVER inflate buildingAndWaterGpuBytes")
        XCTAssertEqual(controller.buildingAndWaterGpuBytes(), baselineBuildingWaterBytes)
        XCTAssertEqual(afterKitsStats.totalGpuBytes,
                       afterKitsStats.buildingAndWaterGpuBytes
                           + afterKitsStats.kitPaletteBytes
                           + afterKitsStats.kitModuleBytes
                           + afterKitsStats.kitTileInstanceBytes)

        // 3. Enforce kit LRU cap: evict unreferenced modules ONLY; keep referenced modules and buildings/water untouched!
        let twoModuleBytes = (subsystem.kitModules["packA/mod_0"]?.byteSize ?? 0)
            + (subsystem.kitModules["packA/mod_1"]?.byteSize ?? 0)
        subsystem.kitMeshBudgetBytes = twoModuleBytes

        let afterEvictStats = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(afterEvictStats.kitModuleCount, 2, "Only the 2 tile-referenced modules should remain")
        XCTAssertNotNil(subsystem.kitModules["packA/mod_0"])
        XCTAssertNotNil(subsystem.kitModules["packA/mod_1"])
        XCTAssertTrue(controller.hasKitModule(key: "packA/mod_0"))
        XCTAssertTrue(controller.hasKitModule(key: "packA/mod_1"))
        XCTAssertFalse(controller.hasKitModule(key: "packA/mod_2"), "Evicted kit module must clear controller registry for lazy reload")
        XCTAssertFalse(controller.hasKitModule(key: "packA/mod_3"))
        XCTAssertFalse(controller.hasKitModule(key: "packA/mod_4"))
        XCTAssertEqual(afterEvictStats.buildingAndWaterGpuBytes, baselineBuildingWaterBytes,
                       "Kit LRU eviction must never touch procedural buildings or water tiles")
    }

    @MainActor
    func testKitTilesThinByZoomAndCullBeyond600m() throws {
        // 1. Unit check on linear density ramp [14.5..16.5] -> [0.25..1.0].
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 14.0), 0.0)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 14.49), 0.0)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 14.5), 0.25, accuracy: 1e-6)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 15.0), 0.4375, accuracy: 1e-6)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 15.5), 0.625, accuracy: 1e-6)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 16.0), 0.8125, accuracy: 1e-6)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 16.5), 1.0, accuracy: 1e-6)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitDensityShare(zoom: 17.0), 1.0, accuracy: 1e-6)

        XCTAssertEqual(EndureWorldRenderSubsystem.kitThinnedCount(instanceCount: 16, share: 0.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitThinnedCount(instanceCount: 16, share: 0.25), 4)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitThinnedCount(instanceCount: 16, share: 0.4375), 7)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitThinnedCount(instanceCount: 16, share: 0.8125), 13)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitThinnedCount(instanceCount: 16, share: 1.0), 16)
        XCTAssertEqual(EndureWorldRenderSubsystem.kitThinnedCount(instanceCount: 1, share: 0.25), 1,
                       "At least 1 instance must be kept per non-empty range when share > 0")

        // 2. Subsystem zoom-thinning + 600 m padded-AABB culling test (near tile vs 2.2 km far tile).
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestCullShadowFallback")
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))

        final class DirectControllerSource: EndureRenderSource, @unchecked Sendable {
            let controller: ImmersiveMapEndureController
            init(_ controller: ImmersiveMapEndureController) { self.controller = controller }
            func currentEndureSnapshot() -> EndureWorldSnapshot? { controller.snapshot() }
            func reportGpuMemoryBytes(_ bytes: Int) { controller.updateGpuMemoryBytes(bytes) }
            func reportGpuStats(_ stats: EndureGpuStats) { controller.updateGpuStats(stats) }
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) { controller.evictKitModules(evicted) }
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func requestOverlayFrame() {}
        }

        let controller = ImmersiveMapEndureController()
        let source = DirectControllerSource(controller)
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: depthDisabled,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        let verts: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-2, -2, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 2, -2, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 2,  2, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>(-2,  2, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5))
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        controller.registerKitModule(key: "mod-a", paletteId: "default", vertices: verts, stdIndices: indices, nightIndices: [])

        var instances: [EndureKitTileInstance] = []
        for i in 0 ..< 16 {
            let x = Float(i % 4) * 8.0 - 12.0
            let y = Float(i / 4) * 8.0 - 12.0
            instances.append(EndureKitTileInstance(
                row0: SIMD4<Float>(1, 0, 0, x),
                row1: SIMD4<Float>(0, 1, 0, y),
                row2: SIMD4<Float>(0, 0, 1, 0),
                flags: 0,
                seed: Float(i + 1) * 0.01
            ))
        }
        let ranges = [EndureKitTileRange(moduleKey: "mod-a", firstInstance: 0, instanceCount: 16)]

        let nearLat = 37.4005
        let nearLng = -122.1102
        controller.upsertKitTileInstances(tileKey: "near", tileLat: nearLat, tileLng: nearLng, instances: instances, ranges: ranges)
        // Far tile ~2.2 km north (well beyond 600 m cull distance).
        controller.upsertKitTileInstances(tileKey: "far", tileLat: nearLat + 0.02, tileLng: nearLng, instances: instances, ranges: ranges)
        _ = subsystem.syncSnapshotForTesting(controller.snapshot())

        let nearTile = try XCTUnwrap(subsystem.kitTiles["near"])
        XCTAssertEqual(nearTile.aabbMinM.x, -12.0 - EndureWorldRenderSubsystem.kitTileAABBPadMetres, accuracy: 1e-4)
        XCTAssertEqual(nearTile.aabbMaxM.x,  12.0 + EndureWorldRenderSubsystem.kitTileAABBPadMetres, accuracy: 1e-4)

        let renderMapSize: Double = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: nearLat * .pi / 180.0, longitude: nearLng * .pi / 180.0)
        let flatPan = SIMD2<Double>(1.0 - 2.0 * merc.x, 1.0 - 2.0 * merc.y)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: nearLat * .pi / 180.0, renderMapSize: renderMapSize))
        // Place camera eye 150 m above the near tile origin (well within 600 m of near, >2 km from far).
        let eyePos = SIMD3<Float>(0, 0, 150.0 * upm)

        // z14 (< 14.5): 0 drawn instances.
        subsystem.prepareKitTileDraws(planningZoom: 14.0, cameraEye: eyePos, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        XCTAssertEqual(subsystem.kitDrawnInstancesLastFrame, 0)
        XCTAssertEqual(subsystem.computeGpuStats().kitDrawnInstancesLastFrame, 0)

        // z16: near tile thinned to ceil(16 * 0.8125) = 13; far tile culled (> 600 m).
        subsystem.prepareKitTileDraws(planningZoom: 16.0, cameraEye: eyePos, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        let drawnZ16 = subsystem.kitDrawnInstancesLastFrame
        XCTAssertEqual(drawnZ16, 13, "z16 must draw ceil(16 * 0.8125) = 13 from near tile and 0 from 2.2 km far tile")

        // z17 (>= 16.5): near tile draws 100% (16); far tile culled (> 600 m).
        subsystem.prepareKitTileDraws(planningZoom: 17.0, cameraEye: eyePos, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        let drawnZ17 = subsystem.kitDrawnInstancesLastFrame
        XCTAssertEqual(drawnZ17, 16, "z17 must draw 100% (16) from near tile and 0 from 2.2 km far tile")
        XCTAssertLessThan(drawnZ16, drawnZ17)

        // 3. GPU vertex-shader 600 m collapse test (EndureKitTiles.metal):
        // Camera at (0, 0, 10). Left instance at (-5, 0, 0) (~11 m away -> visible),
        // right instance at (700, 0, 0) (700 m away -> collapsed to (0, 0, 2, 1) outside frustum).
        let packed = try XCTUnwrap(EndureKitModuleBufferLayout.makeBuffer(
            device: device, label: "TestCullModule", vertices: verts, stdIndices: indices, nightIndices: []
        ))
        let gpuInstances: [EndureKitTileInstance] = [
            EndureKitTileInstance(row0: SIMD4<Float>(1, 0, 0, -5), row1: SIMD4<Float>(0, 1, 0, 0), row2: SIMD4<Float>(0, 0, 1, 0)),
            EndureKitTileInstance(row0: SIMD4<Float>(1, 0, 0, 700), row1: SIMD4<Float>(0, 1, 0, 0), row2: SIMD4<Float>(0, 0, 1, 0))
        ]
        let instBuf = try XCTUnwrap(device.makeBuffer(
            bytes: gpuInstances,
            length: gpuInstances.count * MemoryLayout<EndureKitTileInstance>.stride,
            options: .storageModeShared
        ))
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

        // Map x in [-1000..1000] to clip [-1..1] so a non-culled instance at x=700 would land on the right half.
        let wideOrtho = simd_float4x4(columns: (
            SIMD4<Float>(0.001, 0, 0, 0),
            SIMD4<Float>(0, 0.1, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(0, 0, 0.5, 1)
        ))
        var bldgCam = EndureBuildingCamera(projectionView: wideOrtho, cameraPos: SIMD4<Float>(0, 0, 10, 1))
        var tileUniform = EndureKitTileUniform(model: matrix_identity_float4x4, originAndScale: SIMD4<Float>(0, 0, 0, 1))
        var env = EndureEnvironmentSettings.default.makeUniforms(frameTimeSeconds: 0)

        // Draw ONLY the 700 m instance (instance index 1) and verify zero pixels are written.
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
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        enc.setRenderPipelineState(resources.kitTilePipeline)
        var disabledKitRelief = EndureKitReliefUniforms.disabled
        enc.setVertexBuffer(packed.buffer, offset: packed.layout.vertexOffset, index: 0)
        enc.setVertexBuffer(instBuf, offset: MemoryLayout<EndureKitTileInstance>.stride, index: 1)
        enc.setVertexBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
        enc.setVertexBytes(&tileUniform, length: MemoryLayout<EndureKitTileUniform>.stride, index: 3)
        enc.setVertexBytes(&disabledKitRelief, length: MemoryLayout<EndureKitReliefUniforms>.stride, index: 4)
        enc.setVertexTexture(resources.fallbackReliefTexture, index: 0)
        enc.setFragmentBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.setFragmentTexture(resources.fallbackKitPaletteTexture, index: 0)
        enc.drawIndexedPrimitives(type: .triangle,
                                  indexCount: packed.layout.stdIndexCount,
                                  indexType: .uint32,
                                  indexBuffer: packed.buffer,
                                  indexBufferOffset: packed.layout.stdIndexOffset,
                                  instanceCount: 1)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        var farSum = 0
        for p in stride(from: 0, to: pixels.count, by: 4) {
            farSum += Int(pixels[p]) + Int(pixels[p + 1]) + Int(pixels[p + 2])
        }
        XCTAssertEqual(farSum, 0, "Instance at 700 m (> 600 m) must be collapsed outside frustum by endureKitTileVertex")
    }

    func testImmKitContentsReadRoundtripAndValidation() throws {
        // 1. FNV-1a 64-bit reference vectors.
        XCTAssertEqual(fnv1a64(""), 0xcbf29ce484222325)
        XCTAssertEqual(fnv1a64("a"), 0xaf63dc4c8601ec8c)
        XCTAssertEqual(fnv1a64("foobar"), 0x85944171f73967e8)

        // 2. Valid multi-module roundtrip (both std+night, std-only, night-only).
        let vertsA: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-2, -1, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.1, 0.2)),
            EndureKitVertex(pos: SIMD3<Float>( 2, -1, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.9, 0.2)),
            EndureKitVertex(pos: SIMD3<Float>( 2,  3, 4), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.9, 0.8)),
            EndureKitVertex(pos: SIMD3<Float>(-2,  3, 4), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.1, 0.8)),
        ]
        let vertsB: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(1, 0, 0), uv: SIMD2<Float>(0.25, 0.25)),
            EndureKitVertex(pos: SIMD3<Float>(1, 0, 0), normal: SIMD3<Float>(1, 0, 0), uv: SIMD2<Float>(0.75, 0.25)),
            EndureKitVertex(pos: SIMD3<Float>(0, 1, 2), normal: SIMD3<Float>(1, 0, 0), uv: SIMD2<Float>(0.25, 0.75)),
        ]
        let validData = writeImmKit(modules: [
            ImmKitModuleInput(id: "house_both", vertices: vertsA, stdIndices: [0, 1, 2, 0, 2, 3], nightIndices: [1, 2, 3]),
            ImmKitModuleInput(id: "shed_std_only", vertices: vertsB, stdIndices: [0, 1, 2], nightIndices: []),
            ImmKitModuleInput(id: "lantern_night_only", vertices: vertsB, stdIndices: [], nightIndices: [0, 2, 1]),
        ])

        let contents = try ImmKitContents.read(validData)
        XCTAssertEqual(contents.modules.count, 3)
        XCTAssertEqual(contents.byteCount, validData.count)

        let m0 = try XCTUnwrap(contents.module(id: "house_both"))
        XCTAssertEqual(m0.idHash, fnv1a64("house_both"))
        XCTAssertEqual(m0.vertexCount, 4)
        XCTAssertEqual(m0.stdIndexCount, 6)
        XCTAssertEqual(m0.nightIndexCount, 3)
        XCTAssertEqual(m0.vertexOffset % 256, 0)
        XCTAssertEqual(m0.stdIndexOffset % 256, 0)
        XCTAssertEqual(m0.nightIndexOffset % 256, 0)
        XCTAssertEqual(m0.aabbMin, SIMD3<Float>(-2, -1, 0))
        XCTAssertEqual(m0.aabbMax, SIMD3<Float>(2, 3, 4))

        let m1 = try XCTUnwrap(contents.module(id: "shed_std_only"))
        XCTAssertEqual(m1.stdIndexCount, 3)
        XCTAssertEqual(m1.nightIndexCount, 0)
        XCTAssertEqual(m1.nightIndexOffset, 0)

        let m2 = try XCTUnwrap(contents.module(id: "lantern_night_only"))
        XCTAssertEqual(m2.stdIndexCount, 0)
        XCTAssertEqual(m2.stdIndexOffset, 0)
        XCTAssertEqual(m2.nightIndexCount, 3)

        // 3. Malformed inputs helper.
        func assertMalformed(_ data: Data, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertThrowsError(try ImmKitContents.read(data), label, file: file, line: line) { error in
                guard case ImmKitError.malformed = error else {
                    XCTFail("\(label): expected ImmKitError.malformed, got \(error)", file: file, line: line)
                    return
                }
            }
        }
        func writeU32(_ data: inout Data, at offset: Int, _ value: UInt32) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { bytes in
                data.replaceSubrange(offset ..< (offset + 4), with: bytes)
            }
        }

        // Truncated header.
        assertMalformed(Data(repeating: 0, count: 16), "truncated header")

        // Bad magic.
        var badMagic = validData
        badMagic[0] = 0x58
        assertMalformed(badMagic, "bad magic")

        // Bad version.
        var badVersion = validData
        writeU32(&badVersion, at: 4, 2)
        assertMalformed(badVersion, "bad version")

        // Zero moduleCount.
        assertMalformed(writeImmKit(modules: []), "zero moduleCount")

        // Non-zero reserved word.
        var badReserved = validData
        writeU32(&badReserved, at: 20, 1)
        assertMalformed(badReserved, "non-zero reserved")

        // Wrong stringTableOffset.
        var badStringOffset = validData
        writeU32(&badStringOffset, at: 12, 24)
        assertMalformed(badStringOffset, "wrong stringTableOffset")

        // String table out of bounds.
        var badStringLen = validData
        writeU32(&badStringLen, at: 16, UInt32(validData.count + 16))
        assertMalformed(badStringLen, "string table OOB")

        // Invalid UTF-8 in module name.
        var badUtf8 = validData
        let strOff = 24 + 3 * 64
        badUtf8[strOff] = 0xFF
        badUtf8[strOff + 1] = 0xFE
        assertMalformed(badUtf8, "invalid UTF-8 name")

        // Hash mismatch.
        var badHash = validData
        badHash[24] ^= 0x01
        assertMalformed(badHash, "hash mismatch")

        // Duplicate module ID.
        let dupData = writeImmKit(modules: [
            ImmKitModuleInput(id: "dup", vertices: vertsB, stdIndices: [0, 1, 2]),
            ImmKitModuleInput(id: "dup", vertices: vertsB, stdIndices: [0, 1, 2]),
        ])
        assertMalformed(dupData, "duplicate module id")

        // Unaligned vertexOffset (not multiple of 256).
        var unalignedVert = validData
        writeU32(&unalignedVert, at: 24 + 16, UInt32(m0.vertexOffset + 4))
        assertMalformed(unalignedVert, "unaligned vertexOffset")

        // Unaligned stdIndexOffset.
        var unalignedStd = validData
        writeU32(&unalignedStd, at: 24 + 24, UInt32(m0.stdIndexOffset + 4))
        assertMalformed(unalignedStd, "unaligned stdIndexOffset")

        // Non-zero nightIndexOffset when nightIndexCount == 0 (module 1).
        var nonZeroEmptyNight = validData
        writeU32(&nonZeroEmptyNight, at: 24 + 64 + 32, 256)
        assertMalformed(nonZeroEmptyNight, "non-zero nightIndexOffset with zero count")

        // Index count not multiple of 3.
        var badTriCount = validData
        writeU32(&badTriCount, at: 24 + 28, 5)
        assertMalformed(badTriCount, "stdIndexCount not multiple of 3")

        // Out-of-range vertex index (index >= vertexCount).
        let badIndexData = writeImmKit(modules: [
            ImmKitModuleInput(id: "oob_idx", vertices: vertsB, stdIndices: [0, 1, 99]),
        ])
        assertMalformed(badIndexData, "index >= vertexCount")

        // Out-of-range night index.
        let badNightIndexData = writeImmKit(modules: [
            ImmKitModuleInput(id: "oob_night", vertices: vertsB, stdIndices: [], nightIndices: [0, 3, 1]),
        ])
        assertMalformed(badNightIndexData, "night index >= vertexCount")

        // Non-finite AABB.
        let nanAabb = writeImmKit(modules: [
            ImmKitModuleInput(
                id: "nan_aabb",
                vertices: vertsB,
                stdIndices: [0, 1, 2],
                aabbMin: SIMD3<Float>(.nan, 0, 0),
                aabbMax: SIMD3<Float>(1, 1, 1)
            ),
        ])
        assertMalformed(nanAabb, "NaN AABB")

        // Inverted AABB (min > max).
        let invAabb = writeImmKit(modules: [
            ImmKitModuleInput(
                id: "inv_aabb",
                vertices: vertsB,
                stdIndices: [0, 1, 2],
                aabbMin: SIMD3<Float>(5, 0, 0),
                aabbMax: SIMD3<Float>(1, 1, 1)
            ),
        ])
        assertMalformed(invAabb, "inverted AABB")

        // Truncated geometry block.
        let truncatedGeom = validData.prefix(validData.count - 4)
        assertMalformed(Data(truncatedGeom), "truncated geometry block")
    }

    @MainActor
    func testImmKitPackLoadAndDirectMetalModuleRegistration() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: false)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestImmKitShadowFallback")
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))

        final class DirectControllerSource: EndureRenderSource, @unchecked Sendable {
            let controller: ImmersiveMapEndureController
            init(_ controller: ImmersiveMapEndureController) { self.controller = controller }
            func currentEndureSnapshot() -> EndureWorldSnapshot? { controller.snapshot() }
            func reportGpuMemoryBytes(_ bytes: Int) { controller.updateGpuMemoryBytes(bytes) }
            func reportGpuStats(_ stats: EndureGpuStats) { controller.updateGpuStats(stats) }
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) { controller.evictKitModules(evicted) }
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func requestOverlayFrame() {}
        }

        let controller = ImmersiveMapEndureController()
        let source = DirectControllerSource(controller)
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: depthDisabled,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        let verts: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-3.5, -2.0, 0.0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.125, 0.25)),
            EndureKitVertex(pos: SIMD3<Float>( 3.5, -2.0, 0.0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.875, 0.25)),
            EndureKitVertex(pos: SIMD3<Float>( 3.5,  2.0, 6.0), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.875, 0.75)),
            EndureKitVertex(pos: SIMD3<Float>(-3.5,  2.0, 6.0), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.125, 0.75)),
        ]
        let stdIdx: [UInt32] = [0, 1, 2, 0, 2, 3]
        let nightIdx: [UInt32] = [0, 3, 1]
        let packData = writeImmKit(modules: [
            ImmKitModuleInput(id: "townhouse_01", vertices: verts, stdIndices: stdIdx, nightIndices: nightIdx),
            ImmKitModuleInput(id: "roof_02", vertices: verts, stdIndices: [0, 1, 2], nightIndices: []),
        ])

        // 1. Controller path: load -> query -> register -> sync to Metal -> verify exact GPU bytes -> unload.
        XCTAssertFalse(controller.hasKitPackImmKit(packName: "europe"))
        XCTAssertFalse(controller.registerKitModuleFromImmKit(
            packName: "europe", moduleId: "townhouse_01", moduleKey: "europe/townhouse_01", paletteId: "europe"
        ))

        let count = try controller.loadKitPackImmKit(packName: "europe", data: packData)
        XCTAssertEqual(count, 2)
        XCTAssertTrue(controller.hasKitPackImmKit(packName: "europe"))
        XCTAssertFalse(controller.registerKitModuleFromImmKit(
            packName: "europe", moduleId: "missing_id", moduleKey: "europe/missing_id", paletteId: "europe"
        ))
        XCTAssertTrue(controller.registerKitModuleFromImmKit(
            packName: "europe", moduleId: "townhouse_01", moduleKey: "europe/townhouse_01", paletteId: "europe"
        ))
        XCTAssertTrue(controller.hasKitModule(key: "europe/townhouse_01"))

        let stats = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(stats.kitModuleCount, 1)
        let gpuMod = try XCTUnwrap(subsystem.kitModules["europe/townhouse_01"])
        XCTAssertEqual(gpuMod.paletteId, "europe")
        XCTAssertEqual(gpuMod.vertexOffset, 0)
        XCTAssertEqual(gpuMod.stdIndexOffset % 256, 0)
        XCTAssertEqual(gpuMod.nightIndexOffset % 256, 0)
        XCTAssertEqual(gpuMod.stdIndexCount, stdIdx.count)
        XCTAssertEqual(gpuMod.nightIndexCount, nightIdx.count)

        // Verify raw GPU MTLBuffer contents match original vertices & indices byte-for-byte.
        let bufPtr = gpuMod.buffer.contents()
        let gpuVerts = Array(UnsafeBufferPointer(
            start: bufPtr.advanced(by: gpuMod.vertexOffset).assumingMemoryBound(to: EndureKitVertex.self),
            count: verts.count
        ))
        XCTAssertEqual(gpuVerts, verts)

        let gpuStd = Array(UnsafeBufferPointer(
            start: bufPtr.advanced(by: gpuMod.stdIndexOffset).assumingMemoryBound(to: UInt32.self),
            count: stdIdx.count
        ))
        XCTAssertEqual(gpuStd, stdIdx)

        let gpuNight = Array(UnsafeBufferPointer(
            start: bufPtr.advanced(by: gpuMod.nightIndexOffset).assumingMemoryBound(to: UInt32.self),
            count: nightIdx.count
        ))
        XCTAssertEqual(gpuNight, nightIdx)

        // Unload pack frees pack lookup while preserving already-registered GPU module.
        controller.unloadKitPackImmKit(packName: "europe")
        XCTAssertFalse(controller.hasKitPackImmKit(packName: "europe"))
        XCTAssertFalse(controller.registerKitModuleFromImmKit(
            packName: "europe", moduleId: "roof_02", moduleKey: "europe/roof_02", paletteId: "europe"
        ))
        let postUnloadStats = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(postUnloadStats.kitModuleCount, 1)
        XCTAssertNotNil(subsystem.kitModules["europe/townhouse_01"])

        // 2. Direct EndureWorldRenderSubsystem path (zero intermediate buffer copy into MTLBuffer).
        XCTAssertFalse(subsystem.hasKitPackImmKit(packName: "direct_pack"))
        let directCount = try subsystem.loadKitPackImmKit(packName: "direct_pack", data: packData)
        XCTAssertEqual(directCount, 2)
        XCTAssertTrue(subsystem.hasKitPackImmKit(packName: "direct_pack"))
        XCTAssertTrue(subsystem.registerKitModuleFromImmKit(
            packName: "direct_pack", moduleId: "roof_02", moduleKey: "direct/roof_02", paletteId: "europe"
        ))
        let directMod = try XCTUnwrap(subsystem.kitModules["direct/roof_02"])
        XCTAssertEqual(directMod.stdIndexCount, 3)
        XCTAssertEqual(directMod.nightIndexCount, 0)
        let directVerts = Array(UnsafeBufferPointer(
            start: directMod.buffer.contents().advanced(by: directMod.vertexOffset).assumingMemoryBound(to: EndureKitVertex.self),
            count: verts.count
        ))
        XCTAssertEqual(directVerts, verts)

        // Directly-registered module survives snapshot sync and unload.
        subsystem.unloadKitPackImmKit(packName: "direct_pack")
        XCTAssertFalse(subsystem.hasKitPackImmKit(packName: "direct_pack"))
        let finalStats = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(finalStats.kitModuleCount, 2)
        XCTAssertNotNil(subsystem.kitModules["direct/roof_02"])
    }

    func testImmKitV2HeaderDirectoryChunkRoundtripAndValidation() throws {
        let vertsA: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-3, -2, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.1, 0.2)),
            EndureKitVertex(pos: SIMD3<Float>( 3, -2, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.9, 0.2)),
            EndureKitVertex(pos: SIMD3<Float>( 3,  4, 5), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.9, 0.8)),
            EndureKitVertex(pos: SIMD3<Float>(-3,  4, 5), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.1, 0.8)),
        ]
        let vertsB: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(1, 0, 0), uv: SIMD2<Float>(0.25, 0.25)),
            EndureKitVertex(pos: SIMD3<Float>(2, 0, 0), normal: SIMD3<Float>(1, 0, 0), uv: SIMD2<Float>(0.75, 0.25)),
            EndureKitVertex(pos: SIMD3<Float>(0, 2, 3), normal: SIMD3<Float>(1, 0, 0), uv: SIMD2<Float>(0.25, 0.75)),
        ]
        let stdA: [UInt32] = [0, 1, 2, 0, 2, 3]
        let nightA: [UInt32] = [1, 2, 3]
        let stdB: [UInt32] = [0, 1, 2]
        let nightC: [UInt32] = [0, 2, 1]

        let modules = [
            ImmKitModuleInput(id: "house_both", vertices: vertsA, stdIndices: stdA, nightIndices: nightA),
            ImmKitModuleInput(id: "shed_std_only", vertices: vertsB, stdIndices: stdB, nightIndices: []),
            ImmKitModuleInput(id: "lantern_night_only", vertices: vertsB, stdIndices: [], nightIndices: nightC),
        ]

        // 1. Roundtrip with both deflate-raw (default) and raw codecs.
        for codec in [ImmKitV2Codec.deflateRaw, ImmKitV2Codec.raw] {
            let archive = try writeImmKitV2(modules: modules, dirCodec: codec, moduleCodec: codec)

            // Range-friendly 32-byte header read (no directory/payload bytes needed).
            let header = try ImmKitV2Header.read(Data(archive.prefix(ImmKitV2Header.byteCount)))
            XCTAssertEqual(header.moduleCount, 3)
            XCTAssertEqual(header.dirCodec, codec)
            XCTAssertEqual(header.dirOffset, 32)
            XCTAssertGreaterThan(header.dirCompressedBytes, 0)
            XCTAssertGreaterThanOrEqual(header.dirUncompressedBytes, 8 + 3 * 72)
            XCTAssertEqual(header.dirEndOffset, 32 + header.dirCompressedBytes)

            // Range-friendly directory read from [0 .. dirEndOffset] prefix ONLY.
            let dirPrefix = Data(archive.prefix(header.dirEndOffset))
            let dir = try ImmKitV2Directory.read(dirPrefix)
            XCTAssertEqual(dir.header, header)
            XCTAssertEqual(dir.entries.count, 3)

            // Also verify direct directory-block read [32 .. dirEndOffset] with header.
            let dirOnly = Data(archive[header.dirOffset ..< header.dirEndOffset])
            let dir2 = try ImmKitV2Directory.read(dirOnly, header: header)
            XCTAssertEqual(dir2, dir)

            let e0 = try XCTUnwrap(dir.entry(for: "house_both"))
            XCTAssertEqual(e0.idHash, fnv1a64("house_both"))
            XCTAssertEqual(e0.payloadOffset % 256, 0)
            XCTAssertGreaterThanOrEqual(e0.payloadOffset, UInt64(header.dirEndOffset))
            XCTAssertEqual(e0.vertexCount, vertsA.count)
            XCTAssertEqual(e0.stdIndexCount, stdA.count)
            XCTAssertEqual(e0.nightIndexCount, nightA.count)
            XCTAssertEqual(e0.uncompressedBytes, vertsA.count * 32 + stdA.count * 4 + nightA.count * 4)
            XCTAssertEqual(e0.moduleCodec, codec)
            XCTAssertEqual(e0.aabbMin, SIMD3<Float>(-3, -2, 0))
            XCTAssertEqual(e0.aabbMax, SIMD3<Float>(3, 4, 5))

            // Range-slice e0 chunk and decode.
            let chunk0 = Data(archive[Int(e0.payloadOffset) ..< Int(e0.payloadEndOffset)])
            let decoded0 = try decodeImmKitV2Chunk(
                vertexCount: e0.vertexCount,
                stdIndexCount: e0.stdIndexCount,
                nightIndexCount: e0.nightIndexCount,
                codec: e0.moduleCodec,
                chunkData: chunk0
            )
            XCTAssertEqual(decoded0.count, e0.uncompressedBytes)
            decoded0.withUnsafeBytes { raw in
                let base = raw.baseAddress!
                let outVerts = Array(UnsafeBufferPointer(
                    start: base.assumingMemoryBound(to: EndureKitVertex.self),
                    count: vertsA.count
                ))
                XCTAssertEqual(outVerts, vertsA)
                let outStd = Array(UnsafeBufferPointer(
                    start: base.advanced(by: e0.vertexByteCount).assumingMemoryBound(to: UInt32.self),
                    count: stdA.count
                ))
                XCTAssertEqual(outStd, stdA)
                let outNight = Array(UnsafeBufferPointer(
                    start: base.advanced(by: e0.vertexByteCount + e0.stdIndexByteCount).assumingMemoryBound(to: UInt32.self),
                    count: nightA.count
                ))
                XCTAssertEqual(outNight, nightA)
            }

            let e1 = try XCTUnwrap(dir.entry(for: "shed_std_only"))
            XCTAssertEqual(e1.payloadOffset % 256, 0)
            XCTAssertEqual(e1.nightIndexCount, 0)
            let e2 = try XCTUnwrap(dir.entry(for: "lantern_night_only"))
            XCTAssertEqual(e2.payloadOffset % 256, 0)
            XCTAssertEqual(e2.stdIndexCount, 0)
            XCTAssertNil(dir.entry(for: "nonexistent"))
        }

        // 2. Verify genuine RFC 1951 raw deflate wire compatibility (no zlib 0x78 header / Adler-32).
        // Construct a single RFC 1951 uncompressed stored block (BFINAL=1, BTYPE=00):
        // header byte 0x01, LEN (LE u16), NLEN (~LEN LE u16), raw payload bytes.
        let rawArchive = try writeImmKitV2(modules: [modules[1]], dirCodec: .raw, moduleCodec: .raw)
        let rawDir = try ImmKitV2Directory.read(rawArchive)
        let rawEntry = try XCTUnwrap(rawDir.entry(for: "shed_std_only"))
        let rawChunk = Data(rawArchive[Int(rawEntry.payloadOffset) ..< Int(rawEntry.payloadEndOffset)])
        let len = UInt16(rawChunk.count)
        let nlen = ~len
        var rfc1951StoredBlock = Data([
            0x01,
            UInt8(len & 0xFF), UInt8(len >> 8),
            UInt8(nlen & 0xFF), UInt8(nlen >> 8),
        ])
        rfc1951StoredBlock.append(rawChunk)
        let inflatedRfc1951 = try decodeImmKitV2Chunk(
            vertexCount: rawEntry.vertexCount,
            stdIndexCount: rawEntry.stdIndexCount,
            nightIndexCount: rawEntry.nightIndexCount,
            codec: .deflateRaw,
            chunkData: rfc1951StoredBlock
        )
        XCTAssertEqual(inflatedRfc1951, rawChunk, "COMPRESSION_ZLIB must decode pure RFC 1951 raw deflate blocks")

        // 3. Validation error tests.
        let validDeflate = try writeImmKitV2(modules: modules, dirCodec: .deflateRaw, moduleCodec: .deflateRaw)
        func writeU32(_ data: inout Data, at offset: Int, _ value: UInt32) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { bytes in
                data.replaceSubrange(offset ..< (offset + 4), with: bytes)
            }
        }
        func assertHeaderMalformed(_ data: Data, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertThrowsError(try ImmKitV2Header.read(data), label, file: file, line: line) { error in
                guard case ImmKitError.malformed = error else {
                    XCTFail("\(label): expected ImmKitError.malformed, got \(error)", file: file, line: line)
                    return
                }
            }
        }
        func assertDirMalformed(_ data: Data, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertThrowsError(try ImmKitV2Directory.read(data), label, file: file, line: line) { error in
                guard case ImmKitError.malformed = error else {
                    XCTFail("\(label): expected ImmKitError.malformed, got \(error)", file: file, line: line)
                    return
                }
            }
        }

        // Truncated header.
        assertHeaderMalformed(Data(repeating: 0, count: 24), "truncated v2 header")

        // Bad magic.
        var badMagic = validDeflate
        badMagic[0] = 0x58
        assertHeaderMalformed(badMagic, "bad magic")

        // Wrong version (v1 instead of v2).
        var badVersion = validDeflate
        writeU32(&badVersion, at: 4, 1)
        assertHeaderMalformed(badVersion, "wrong version")

        // Zero moduleCount.
        assertHeaderMalformed(try writeImmKitV2(modules: []), "zero moduleCount")

        // Unsupported dirCodec.
        var badCodec = validDeflate
        writeU32(&badCodec, at: 12, 9)
        assertHeaderMalformed(badCodec, "unsupported dirCodec")

        // Wrong dirOffset (!= 32).
        var badDirOffset = validDeflate
        writeU32(&badDirOffset, at: 16, 40)
        assertHeaderMalformed(badDirOffset, "wrong dirOffset")

        // Non-zero reserved word.
        var badReserved = validDeflate
        writeU32(&badReserved, at: 28, 1)
        assertHeaderMalformed(badReserved, "non-zero reserved")

        // Truncated directory block.
        let hdr = try ImmKitV2Header.read(validDeflate)
        assertDirMalformed(Data(validDeflate.prefix(hdr.dirEndOffset - 1)), "truncated directory block")

        // Corrupt deflate-raw directory bytes.
        var corruptDir = validDeflate
        corruptDir[32] ^= 0xFF
        corruptDir[33] ^= 0xAA
        assertDirMalformed(corruptDir, "corrupt deflate-raw directory")

        // Duplicate module ID.
        let dupArchive = try writeImmKitV2(modules: [
            ImmKitModuleInput(id: "dup", vertices: vertsB, stdIndices: stdB),
            ImmKitModuleInput(id: "dup", vertices: vertsB, stdIndices: stdB),
        ])
        assertDirMalformed(dupArchive, "duplicate module id")

        // Non-finite AABB.
        let nanArchive = try writeImmKitV2(modules: [
            ImmKitModuleInput(
                id: "nan_aabb",
                vertices: vertsB,
                stdIndices: stdB,
                aabbMin: SIMD3<Float>(.nan, 0, 0),
                aabbMax: SIMD3<Float>(1, 1, 1)
            ),
        ])
        assertDirMalformed(nanArchive, "NaN AABB")

        // Unaligned payloadOffset (modify raw directory entry directly).
        var unalignedPayload = rawArchive
        writeU32(&unalignedPayload, at: 32 + 8 + 16, UInt32(rawEntry.payloadOffset) + 4)
        assertDirMalformed(unalignedPayload, "unaligned payloadOffset")

        // Chunk validation errors: corrupt deflate, wrong length, out-of-range std/night index, bad tri count.
        let validDir = try ImmKitV2Directory.read(validDeflate)
        let validE0 = try XCTUnwrap(validDir.entry(for: "house_both"))
        let validChunk0 = Data(validDeflate[Int(validE0.payloadOffset) ..< Int(validE0.payloadEndOffset)])

        var corruptChunk = validChunk0
        corruptChunk[0] ^= 0xFF
        XCTAssertThrowsError(try decodeImmKitV2Chunk(
            vertexCount: validE0.vertexCount,
            stdIndexCount: validE0.stdIndexCount,
            nightIndexCount: validE0.nightIndexCount,
            codec: .deflateRaw,
            chunkData: corruptChunk
        ))

        // Inflated output larger than expected (wrong vertexCount).
        XCTAssertThrowsError(try decodeImmKitV2Chunk(
            vertexCount: validE0.vertexCount - 1,
            stdIndexCount: validE0.stdIndexCount,
            nightIndexCount: validE0.nightIndexCount,
            codec: .deflateRaw,
            chunkData: validChunk0
        ))

        // Out-of-range standard index (>= vertexCount).
        let oobStdArchive = try writeImmKitV2(modules: [
            ImmKitModuleInput(id: "oob_std", vertices: vertsB, stdIndices: [0, 1, 99]),
        ])
        let oobStdDir = try ImmKitV2Directory.read(oobStdArchive)
        let oobStdEntry = try XCTUnwrap(oobStdDir.entry(for: "oob_std"))
        let oobStdChunk = Data(oobStdArchive[Int(oobStdEntry.payloadOffset) ..< Int(oobStdEntry.payloadEndOffset)])
        XCTAssertThrowsError(try decodeImmKitV2Chunk(
            vertexCount: oobStdEntry.vertexCount,
            stdIndexCount: oobStdEntry.stdIndexCount,
            nightIndexCount: oobStdEntry.nightIndexCount,
            codec: oobStdEntry.moduleCodec,
            chunkData: oobStdChunk
        ))

        // Out-of-range night index (>= vertexCount).
        let oobNightArchive = try writeImmKitV2(modules: [
            ImmKitModuleInput(id: "oob_night", vertices: vertsB, stdIndices: [], nightIndices: [0, 3, 1]),
        ])
        let oobNightDir = try ImmKitV2Directory.read(oobNightArchive)
        let oobNightEntry = try XCTUnwrap(oobNightDir.entry(for: "oob_night"))
        let oobNightChunk = Data(oobNightArchive[Int(oobNightEntry.payloadOffset) ..< Int(oobNightEntry.payloadEndOffset)])
        XCTAssertThrowsError(try decodeImmKitV2Chunk(
            vertexCount: oobNightEntry.vertexCount,
            stdIndexCount: oobNightEntry.stdIndexCount,
            nightIndexCount: oobNightEntry.nightIndexCount,
            codec: oobNightEntry.moduleCodec,
            chunkData: oobNightChunk
        ))

        // Index count not multiple of 3.
        XCTAssertThrowsError(try decodeImmKitV2Chunk(
            vertexCount: 4,
            stdIndexCount: 5,
            nightIndexCount: 0,
            codec: .raw,
            chunkData: Data(count: 4 * 32 + 5 * 4)
        ))
    }

    @MainActor
    func testImmKitV2ChunkRegistrationExactMetalBufferAndZeroCpuPackBytes() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: false)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestV2ShadowFallback")
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))

        final class DirectControllerSource: EndureRenderSource, @unchecked Sendable {
            let controller: ImmersiveMapEndureController
            init(_ controller: ImmersiveMapEndureController) { self.controller = controller }
            func currentEndureSnapshot() -> EndureWorldSnapshot? { controller.snapshot() }
            func reportGpuMemoryBytes(_ bytes: Int) { controller.updateGpuMemoryBytes(bytes) }
            func reportGpuStats(_ stats: EndureGpuStats) { controller.updateGpuStats(stats) }
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) { controller.evictKitModules(evicted) }
            func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)]) { controller.markKitModulesGpuResident(uploaded) }
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func requestOverlayFrame() {}
        }

        let controller = ImmersiveMapEndureController()
        let source = DirectControllerSource(controller)
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: depthDisabled,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        let verts: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-4.0, -2.5, 0.0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.1, 0.2)),
            EndureKitVertex(pos: SIMD3<Float>( 4.0, -2.5, 0.0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.9, 0.2)),
            EndureKitVertex(pos: SIMD3<Float>( 4.0,  2.5, 7.5), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.9, 0.8)),
            EndureKitVertex(pos: SIMD3<Float>(-4.0,  2.5, 7.5), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.1, 0.8)),
        ]
        let stdIdx: [UInt32] = [0, 1, 2, 0, 2, 3]
        let nightIdx: [UInt32] = [0, 3, 1]

        let archive = try writeImmKitV2(modules: [
            ImmKitModuleInput(id: "villa_01", vertices: verts, stdIndices: stdIdx, nightIndices: nightIdx),
            ImmKitModuleInput(id: "tower_02", vertices: verts, stdIndices: [0, 1, 2], nightIndices: []),
        ], dirCodec: .deflateRaw, moduleCodec: .deflateRaw)

        let dir = try ImmKitV2Directory.read(archive)
        let e1 = try XCTUnwrap(dir.entry(for: "villa_01"))
        let e2 = try XCTUnwrap(dir.entry(for: "tower_02"))
        let chunk1 = Data(archive[Int(e1.payloadOffset) ..< Int(e1.payloadEndOffset)])
        let chunk2 = Data(archive[Int(e2.payloadOffset) ..< Int(e2.payloadEndOffset)])

        // 1. Controller path: register compressed chunk -> sync -> verify exact MTLBuffer & kitCpuPackBytes == 0.
        let ok1 = try controller.registerKitModuleImmKitV2Chunk(
            moduleKey: "europe/villa_01",
            paletteId: "europe",
            vertexCount: e1.vertexCount,
            stdIndexCount: e1.stdIndexCount,
            nightIndexCount: e1.nightIndexCount,
            codec: e1.moduleCodec,
            chunkData: chunk1
        )
        XCTAssertTrue(ok1)
        XCTAssertTrue(controller.hasKitModule(key: "europe/villa_01"))

        let statsAfterCtrl = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(statsAfterCtrl.kitModuleCount, 1)
        XCTAssertEqual(statsAfterCtrl.kitCpuPackBytes, 0, "IMKT v2 chunk registration must retain 0 CPU pack bytes")
        XCTAssertEqual(controller.gpuStats.kitCpuPackBytes, 0)

        // Confirm controller dropped the staging CPU Data immediately after GPU upload.
        if case .gpuResident = controller.snapshot().kitModules["europe/villa_01"]?.geometry {
            // Expected zero-retained-CPU state.
        } else {
            XCTFail("Controller must release IMKT v2 CPU staging Data immediately upon GPU upload")
        }

        let gpuMod1 = try XCTUnwrap(subsystem.kitModules["europe/villa_01"])
        XCTAssertEqual(gpuMod1.paletteId, "europe")
        XCTAssertEqual(gpuMod1.vertexOffset, 0)
        XCTAssertEqual(gpuMod1.stdIndexOffset % 256, 0)
        XCTAssertEqual(gpuMod1.nightIndexOffset % 256, 0)
        XCTAssertEqual(gpuMod1.stdIndexCount, stdIdx.count)
        XCTAssertEqual(gpuMod1.nightIndexCount, nightIdx.count)

        let ptr1 = gpuMod1.buffer.contents()
        XCTAssertEqual(
            Array(UnsafeBufferPointer(start: ptr1.advanced(by: gpuMod1.vertexOffset).assumingMemoryBound(to: EndureKitVertex.self), count: verts.count)),
            verts
        )
        XCTAssertEqual(
            Array(UnsafeBufferPointer(start: ptr1.advanced(by: gpuMod1.stdIndexOffset).assumingMemoryBound(to: UInt32.self), count: stdIdx.count)),
            stdIdx
        )
        XCTAssertEqual(
            Array(UnsafeBufferPointer(start: ptr1.advanced(by: gpuMod1.nightIndexOffset).assumingMemoryBound(to: UInt32.self), count: nightIdx.count)),
            nightIdx
        )

        // 2. Direct EndureWorldRenderSubsystem path: inflates -> copies straight to MTLBuffer -> drops CPU Data immediately.
        let ok2 = try subsystem.registerKitModuleImmKitV2Chunk(
            moduleKey: "direct/tower_02",
            paletteId: "europe",
            vertexCount: e2.vertexCount,
            stdIndexCount: e2.stdIndexCount,
            nightIndexCount: e2.nightIndexCount,
            codec: e2.moduleCodec,
            chunkData: chunk2
        )
        XCTAssertTrue(ok2)
        let gpuMod2 = try XCTUnwrap(subsystem.kitModules["direct/tower_02"])
        XCTAssertEqual(gpuMod2.vertexOffset, 0)
        XCTAssertEqual(gpuMod2.stdIndexOffset % 256, 0)
        XCTAssertEqual(gpuMod2.stdIndexCount, 3)
        XCTAssertEqual(gpuMod2.nightIndexCount, 0)
        let ptr2 = gpuMod2.buffer.contents()
        XCTAssertEqual(
            Array(UnsafeBufferPointer(start: ptr2.advanced(by: gpuMod2.vertexOffset).assumingMemoryBound(to: EndureKitVertex.self), count: verts.count)),
            verts
        )
        XCTAssertEqual(
            Array(UnsafeBufferPointer(start: ptr2.advanced(by: gpuMod2.stdIndexOffset).assumingMemoryBound(to: UInt32.self), count: 3)),
            [0, 1, 2]
        )

        let statsAfterDirect = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(statsAfterDirect.kitModuleCount, 2)
        XCTAssertEqual(statsAfterDirect.kitCpuPackBytes, 0)

        // 3. Contrast with legacy v1 retained pack: kitCpuPackBytes reports pack size while loaded, 0 after unload.
        let v1Pack = writeImmKit(modules: [ImmKitModuleInput(id: "legacy", vertices: verts, stdIndices: stdIdx)])
        _ = try controller.loadKitPackImmKit(packName: "legacy", data: v1Pack)
        let statsWithV1 = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(statsWithV1.kitCpuPackBytes, UInt64(v1Pack.count))
        controller.unloadKitPackImmKit(packName: "legacy")
        let statsAfterUnload = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(statsAfterUnload.kitCpuPackBytes, 0)
    }

    @MainActor
    func testKitRefcountedAndDrawnThisFrameLruEviction() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: false)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestLruShadowFallback")
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))

        final class DirectControllerSource: EndureRenderSource, @unchecked Sendable {
            let controller: ImmersiveMapEndureController
            init(_ controller: ImmersiveMapEndureController) { self.controller = controller }
            func currentEndureSnapshot() -> EndureWorldSnapshot? { controller.snapshot() }
            func reportGpuMemoryBytes(_ bytes: Int) { controller.updateGpuMemoryBytes(bytes) }
            func reportGpuStats(_ stats: EndureGpuStats) { controller.updateGpuStats(stats) }
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) { controller.evictKitModules(evicted) }
            func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)]) { controller.markKitModulesGpuResident(uploaded) }
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func requestOverlayFrame() {}
        }

        let controller = ImmersiveMapEndureController()
        let source = DirectControllerSource(controller)
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: depthDisabled,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        let verts = [EndureKitVertex](repeating: EndureKitVertex(
            pos: SIMD3<Float>(1, 2, 3),
            normal: SIMD3<Float>(0, 0, 1),
            uv: SIMD2<Float>(0.5, 0.5)
        ), count: 32)
        let stdIdx: [UInt32] = [0, 1, 2, 0, 2, 3]
        let archive = try writeImmKitV2(modules: [
            ImmKitModuleInput(id: "m", vertices: verts, stdIndices: stdIdx),
        ])
        let dir = try ImmKitV2Directory.read(archive)
        let entry = try XCTUnwrap(dir.entry(for: "m"))
        let chunk = Data(archive[Int(entry.payloadOffset) ..< Int(entry.payloadEndOffset)])

        func registerChunk(_ key: String) throws {
            _ = try controller.registerKitModuleImmKitV2Chunk(
                moduleKey: key,
                paletteId: "default",
                vertexCount: entry.vertexCount,
                stdIndexCount: entry.stdIndexCount,
                nightIndexCount: entry.nightIndexCount,
                codec: entry.moduleCodec,
                chunkData: chunk
            )
            _ = subsystem.syncSnapshotForTesting(controller.snapshot())
        }

        // Register 4 modules across 4 distinct frames so lastUsedFrame strictly increases:
        // mod_0 (oldest) < mod_1 < mod_2 < mod_3 (newest).
        try registerChunk("mod_0")
        try registerChunk("mod_1")
        try registerChunk("mod_2")
        try registerChunk("mod_3")

        let singleModBytes = try XCTUnwrap(subsystem.kitModules["mod_0"]?.byteSize)
        XCTAssertEqual(subsystem.kitModules.count, 4)
        XCTAssertEqual(subsystem.kitModuleEvictionsTotal, 0)
        XCTAssertTrue(subsystem.kitModuleRefcounts.isEmpty)

        // Attach Tile A referencing mod_0 & mod_1, and Tile B referencing mod_1.
        let tileLat = 37.4005
        let tileLng = -122.1102
        let inst = EndureKitTileInstance(zUpMatrix: matrix_identity_float4x4, flags: 0, seed: 1)
        controller.upsertKitTileInstances(
            tileKey: "tileA",
            tileLat: tileLat,
            tileLng: tileLng,
            instances: [inst, inst],
            ranges: [
                EndureKitTileRange(moduleKey: "mod_0", firstInstance: 0, instanceCount: 1),
                EndureKitTileRange(moduleKey: "mod_1", firstInstance: 1, instanceCount: 1),
            ]
        )
        controller.upsertKitTileInstances(
            tileKey: "tileB",
            tileLat: tileLat,
            tileLng: tileLng,
            instances: [inst],
            ranges: [
                EndureKitTileRange(moduleKey: "mod_1", firstInstance: 0, instanceCount: 1),
            ]
        )
        _ = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(subsystem.kitModuleRefcounts["mod_0"], 1)
        XCTAssertEqual(subsystem.kitModuleRefcounts["mod_1"], 2)
        XCTAssertNil(subsystem.kitModuleRefcounts["mod_2"])
        XCTAssertNil(subsystem.kitModuleRefcounts["mod_3"])

        // 1. Tighten budget to 3 modules: only oldest unreferenced module (mod_2) evicts; mod_3 stays.
        subsystem.kitMeshBudgetBytes = singleModBytes * 3
        let afterFirstEvict = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(afterFirstEvict.kitModuleCount, 3)
        XCTAssertEqual(afterFirstEvict.kitModuleEvictionsTotal, 1)
        XCTAssertNil(subsystem.kitModules["mod_2"], "Oldest unreferenced module must evict first")
        XCTAssertFalse(controller.hasKitModule(key: "mod_2"))
        XCTAssertNotNil(subsystem.kitModules["mod_3"], "Newer unreferenced module must survive while within budget")
        XCTAssertNotNil(subsystem.kitModules["mod_0"])
        XCTAssertNotNil(subsystem.kitModules["mod_1"])

        // 2. Tighten budget below the 2 refcounted modules (budget = 1 module):
        // mod_3 (refcount 0) evicts, while mod_0 (refcount 1) & mod_1 (refcount 2) are NEVER evicted.
        subsystem.kitMeshBudgetBytes = singleModBytes
        let afterTightBudget = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(afterTightBudget.kitModuleCount, 2)
        XCTAssertEqual(afterTightBudget.kitModuleEvictionsTotal, 2)
        XCTAssertNil(subsystem.kitModules["mod_3"])
        XCTAssertNotNil(subsystem.kitModules["mod_0"])
        XCTAssertNotNil(subsystem.kitModules["mod_1"])

        // 3. Remove tileB: mod_1 refcount drops from 2 -> 1 (still protected!).
        controller.removeKitTileInstances(tileKey: "tileB")
        let afterRemoveB = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(subsystem.kitModuleRefcounts["mod_1"], 1)
        XCTAssertEqual(afterRemoveB.kitModuleCount, 2)
        XCTAssertEqual(afterRemoveB.kitModuleEvictionsTotal, 2)

        // 4. Draw tileA this frame (populates kitModulesDrawnThisFrame & bumps lastUsedFrame).
        let renderMapSize: Double = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: tileLat * .pi / 180.0, longitude: tileLng * .pi / 180.0)
        let flatPan = SIMD2<Double>(1.0 - 2.0 * merc.x, 1.0 - 2.0 * merc.y)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: tileLat * .pi / 180.0, renderMapSize: renderMapSize))
        let eyePos = SIMD3<Float>(0, 0, 120.0 * upm)

        subsystem.prepareKitTileDraws(planningZoom: 17.0, cameraEye: eyePos, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        XCTAssertTrue(subsystem.kitModulesDrawnThisFrame.contains("mod_0"))
        XCTAssertTrue(subsystem.kitModulesDrawnThisFrame.contains("mod_1"))

        // Remove tileA -> refcounts drop to 0, BUT both modules are in kitModulesDrawnThisFrame -> protected!
        controller.clearKitTileInstances()
        let afterClearSameFrame = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertTrue(subsystem.kitModuleRefcounts.isEmpty)
        XCTAssertEqual(afterClearSameFrame.kitModuleCount, 2, "Modules drawn this frame must NEVER be evicted")
        XCTAssertEqual(afterClearSameFrame.kitModuleEvictionsTotal, 2)

        // 5. Next frame: prepareKitTileDraws runs with no tiles -> kitModulesDrawnThisFrame empties.
        // Now over budget (2 > 1), oldest-first (tie-broken deterministically: mod_0 before mod_1) evicts!
        subsystem.prepareKitTileDraws(planningZoom: 17.0, cameraEye: eyePos, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        XCTAssertTrue(subsystem.kitModulesDrawnThisFrame.isEmpty)
        let afterNextFrame = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(afterNextFrame.kitModuleCount, 1)
        XCTAssertEqual(afterNextFrame.kitModuleEvictionsTotal, 3)
        XCTAssertNil(subsystem.kitModules["mod_0"])
        XCTAssertNotNil(subsystem.kitModules["mod_1"])
        XCTAssertFalse(controller.hasKitModule(key: "mod_0"))
        XCTAssertTrue(controller.hasKitModule(key: "mod_1"))
        XCTAssertEqual(afterNextFrame.kitCpuPackBytes, 0)
    }

    // MARK: - 14. Strict 56-byte v2 Building Vertex Validation (No Legacy v1 Fallback)

    @MainActor
    func testLegacyV1BuildingVertexBufferFailsLoudlyWithoutFabricatingWallUv() throws {
        let device = try MetalTestEnvironment.requireDevice()
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .always
        depthDesc.isDepthWriteEnabled = false
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDesc))
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "V1RejectShadowFallback")

        let controller = ImmersiveMapEndureController()
        let subsystem = EndureWorldRenderSubsystem(device: device,
                                                   source: EmptyEndureRenderSource(),
                                                   resources: resources,
                                                   depthDisabledState: depthDisabled,
                                                   shadowMapTextureProvider: { nil },
                                                   shadowFallbackTexture: shadowFallback)

        // 1. Legacy v1 vertex buffer (4 vertices * 48 bytes = 192 bytes, NOT divisible by 56-byte v2 stride).
        let legacyV1Data = Data(repeating: 0x3F, count: 4 * 48)
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        let indicesData = indices.withUnsafeBufferPointer { Data(buffer: $0) }

        XCTAssertThrowsError(try EndureBuildingVertex.validateBuffers(vertices: legacyV1Data, opaqueIndices: indicesData)) { error in
            XCTAssertEqual(error as? EndureBuildingBufferError,
                           .invalidVertexStride(byteCount: 192, expectedStride: 56, looksLikeLegacyV1: true))
            XCTAssertTrue(error.localizedDescription.contains("48-byte v1"),
                          "Error message must explain legacy 48-byte v1 rejection: \(error.localizedDescription)")
            XCTAssertTrue(error.localizedDescription.contains("wallUv is never fabricated"))
        }

        XCTAssertThrowsError(try controller.upsertProceduralBuildingTileValidated(
            key: "15/100/200",
            tileZ: 15, tileX: 100, tileY: 200,
            tileLat: 37.42, tileLng: -122.08,
            vertices: legacyV1Data,
            opaqueIndices: indicesData,
            contactIndices: Data(),
            buildingPickSpans: []
        )) { error in
            XCTAssertEqual(error as? EndureBuildingBufferError,
                           .invalidVertexStride(byteCount: 192, expectedStride: 56, looksLikeLegacyV1: true))
        }
        XCTAssertEqual(controller.lastBuildingBufferError,
                       .invalidVertexStride(byteCount: 192, expectedStride: 56, looksLikeLegacyV1: true))
        XCTAssertTrue(controller.snapshot().buildingTiles.isEmpty, "Rejected v1 buffer must never enter controller state")

        // 2. Non-throwing upsertProceduralBuildingTile must also reject silently-bad v1 buffers loudly & upload 0 bytes.
        controller.upsertProceduralBuildingTile(
            key: "15/100/201",
            tileZ: 15, tileX: 100, tileY: 201,
            tileLat: 37.42, tileLng: -122.08,
            vertices: legacyV1Data,
            opaqueIndices: indicesData,
            contactIndices: Data(),
            buildingPickSpans: []
        )
        XCTAssertTrue(controller.snapshot().buildingTiles.isEmpty)
        let statsAfterV1 = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertEqual(statsAfterV1.buildingAndWaterGpuBytes, 0, "Legacy v1 buffer must upload 0 GPU bytes")

        // 3. LCM trap: 7 * 48 = 336 bytes == 6 * 56 bytes, but index 6 references vertex #6 -> fails loudly!
        let lcmV1Data = Data(repeating: 0x3F, count: 7 * 48)
        let lcmIndices: [UInt32] = [0, 1, 6]
        let lcmIndicesData = lcmIndices.withUnsafeBufferPointer { Data(buffer: $0) }
        XCTAssertThrowsError(try controller.upsertProceduralBuildingTileValidated(
            key: "15/100/202",
            tileZ: 15, tileX: 100, tileY: 202,
            tileLat: 37.42, tileLng: -122.08,
            vertices: lcmV1Data,
            opaqueIndices: lcmIndicesData,
            contactIndices: Data(),
            buildingPickSpans: []
        )) { error in
            XCTAssertEqual(error as? EndureBuildingBufferError,
                           .indexOutOfBounds(kind: "opaque", maxIndex: 6, vertexCount: 6))
        }

        // 4. Valid 56-byte v2 buffer uploads cleanly.
        let validVerts = [EndureBuildingVertex](repeating: EndureBuildingVertex(
            pos: SIMD3<Float>(0, 10, 0),
            normal: SIMD3<Float>(0, 0, -1),
            uv: SIMD2<Float>(0.5, 0.5),
            wallUv: SIMD2<Float>(3, 10),
            seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)
        ), count: 4)
        let validData = validVerts.withUnsafeBufferPointer { Data(buffer: $0) }
        try controller.upsertProceduralBuildingTileValidated(
            key: "15/100/203",
            tileZ: 15, tileX: 100, tileY: 203,
            tileLat: 37.42, tileLng: -122.08,
            vertices: validData,
            opaqueIndices: indicesData,
            contactIndices: Data(),
            buildingPickSpans: []
        )
        let statsAfterV2 = subsystem.syncSnapshotForTesting(controller.snapshot())
        XCTAssertGreaterThan(statsAfterV2.buildingAndWaterGpuBytes, 0)
    }

    /// Verifies Task 2 fix in `EndureBuildings.metal`: dark `isTagColour` masonry (Row 8, e.g.
    /// Stanford Barn dark wood/red) is NOT blown back up by `/ palLum` at night and stays
    /// substantially darker than a bright `isTagColour` wall.
    func testEndureBuildingsDarkTagColourStaysDarkAtNightOnMetalGPU() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)

        // 2x1 palette: left texel = dark tag wall (Row 8 ~0.14, 0.08, 0.06), right = bright tag wall (~0.85, 0.80, 0.72).
        let paletteRGBA = Data([
            36, 20, 15, 255,
            217, 204, 184, 255,
        ])
        let paletteTex = try XCTUnwrap(EndureSharedResources.makeRGBA8Texture(
            device: device, data: paletteRGBA, width: 2, height: 1, label: "DarkVsBrightTagPalette"
        ))
        // Non-glass (alpha = 0) bright masonry facade atlas texel (~0.75 lum).
        let masonryAtlas = EndureSharedResources.makeSolidRGBA8Texture(
            device: device, rgba: [195, 190, 185, 0], label: "TestMasonryAtlas"
        )

        // Left quad uses palette u = 0.25 (dark tag), right quad uses u = 0.75 (bright tag), both v = 8.5 / 16.0 (Row 8 isTagColour).
        let row8V: Float = 8.5 / 16.0
        let verts: [EndureBuildingVertex] = [
            EndureBuildingVertex(pos: SIMD3<Float>(-8, -4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.25, row8V), wallUv: SIMD2<Float>(0, 5), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-1, -4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.25, row8V), wallUv: SIMD2<Float>(7, 5), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-1,  4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.25, row8V), wallUv: SIMD2<Float>(7, 13), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-8,  4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.25, row8V), wallUv: SIMD2<Float>(0, 13), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),

            EndureBuildingVertex(pos: SIMD3<Float>( 1, -4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.75, row8V), wallUv: SIMD2<Float>(0, 5), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>( 8, -4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.75, row8V), wallUv: SIMD2<Float>(7, 5), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>( 8,  4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.75, row8V), wallUv: SIMD2<Float>(7, 13), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>( 1,  4, 1), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.75, row8V), wallUv: SIMD2<Float>(0, 13), seedFacade: SIMD4<Float>(0.2, 1, 3.0, 0)),
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
        let vb = try XCTUnwrap(device.makeBuffer(bytes: verts, length: verts.count * MemoryLayout<EndureBuildingVertex>.stride))
        let ib = try XCTUnwrap(device.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<UInt32>.stride))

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
        var bldgCam = EndureBuildingCamera(projectionView: ortho, cameraPos: SIMD4<Float>(0, 0, 20, 1))
        var bldgTile = EndureBuildingTile(model: matrix_identity_float4x4, originAndScale: SIMD4<Float>(0, 0, 0, 1))
        var disabledRelief = EndureBuildingReliefUniforms.disabled
        var liftBufSize = UInt32(resources.fallbackBuildingLiftBuffer.length)
        var env = EndureEnvironmentSettings(
            sunDirection: SIMD3<Float>(0.3, 0.6, 0.7),
            nightFactor: 1.0,
            sunColor: SIMD3<Float>(0.1, 0.1, 0.15),
            ambientColor: SIMD3<Float>(0.25, 0.30, 0.42),
            localHour: 22.0
        ).makeUniforms(frameTimeSeconds: 0)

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
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        enc.setRenderPipelineState(resources.buildingPipeline)
        enc.setVertexBuffer(vb, offset: 0, index: 0)
        enc.setVertexBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 2)
        enc.setVertexBytes(&bldgTile, length: MemoryLayout<EndureBuildingTile>.stride, index: 3)
        enc.setVertexBuffer(resources.fallbackBuildingLiftBuffer, offset: 0, index: 4)
        enc.setVertexBytes(&disabledRelief, length: MemoryLayout<EndureBuildingReliefUniforms>.stride, index: 5)
        enc.setVertexBytes(&liftBufSize, length: MemoryLayout<UInt32>.stride, index: 6)
        enc.setFragmentBytes(&bldgCam, length: MemoryLayout<EndureBuildingCamera>.stride, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 1)
        enc.setFragmentTexture(paletteTex, index: 0)
        enc.setFragmentTexture(masonryAtlas, index: 1)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: indices.count, indexType: .uint32, indexBuffer: ib, indexBufferOffset: 0)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        let darkIdx = (32 * width + 18) * 4
        let brightIdx = (32 * width + 46) * 4
        let darkLum = Int(pixels[darkIdx + 2]) + Int(pixels[darkIdx + 1]) + Int(pixels[darkIdx])
        let brightLum = Int(pixels[brightIdx + 2]) + Int(pixels[brightIdx + 1]) + Int(pixels[brightIdx])
        XCTAssertGreaterThan(brightLum, darkLum * 2,
                             "Dark tag wall must remain much darker than bright tag wall at night (darkLum=\(darkLum), brightLum=\(brightLum))")
    }

    func testPropDensityShareAndPerTileBufferReuse() throws {
        // 1. Verify all 4 zoom prefix-thinning tiers match Core/Web/Android exactly.
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 120, zoom: 15.19), 0.0, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 120, zoom: 15.2), 0.30, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 160, zoom: 16.0), 0.65, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 160, zoom: 16.8), 1.0, accuracy: 1e-5)

        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 240, zoom: 14.49), 0.0, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 240, zoom: 14.5), 0.35, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 320, zoom: 16.2), 1.0, accuracy: 1e-5)

        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 600, zoom: 13.49), 0.0, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 600, zoom: 13.5), 0.40, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 600, zoom: 14.5), 0.70, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 700, zoom: 15.5), 1.0, accuracy: 1e-5)

        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 4500, zoom: 8.0), 1.0, accuracy: 1e-5)
        XCTAssertEqual(EndureWorldRenderSubsystem.propDensityShare(maxDrawDistanceMeters: 701, zoom: 11.0), 1.0, accuracy: 1e-5)

        XCTAssertEqual(EndureWorldRenderSubsystem.propThinnedCount(instanceCount: 100, share: 0.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.propThinnedCount(instanceCount: 100, share: 0.30), 30)
        XCTAssertEqual(EndureWorldRenderSubsystem.propThinnedCount(instanceCount: 10, share: 0.35), 4)
        XCTAssertEqual(EndureWorldRenderSubsystem.propThinnedCount(instanceCount: 1, share: 0.30), 1)
        XCTAssertEqual(EndureWorldRenderSubsystem.propThinnedCount(instanceCount: 100, share: 1.0), 100)

        // 2. Verify triple-buffered MTLBuffer reuse does ZERO per-frame allocations after warmup.
        let device = try MetalTestEnvironment.requireDevice()
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let depthDisabledDesc = MTLDepthStencilDescriptor()
        depthDisabledDesc.depthCompareFunction = .always
        depthDisabledDesc.isDepthWriteEnabled = false
        let depthDisabled = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDisabledDesc))
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "PoolTestShadowFallback")

        final class PoolTestSource: EndureRenderSource, @unchecked Sendable {
            var snap: EndureWorldSnapshot?
            func currentEndureSnapshot() -> EndureWorldSnapshot? { snap }
            func reportGpuMemoryBytes(_ bytes: Int) {}
            func reportGpuStats(_ stats: EndureGpuStats) {}
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) {}
            func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)]) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func requestOverlayFrame() {}
        }

        let source = PoolTestSource()
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: depthDisabled,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        let verts: [EndureInstancedVertex] = [
            EndureInstancedVertex(pos: SIMD3<Float>(-1, 0, -1), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0, 0)),
            EndureInstancedVertex(pos: SIMD3<Float>(1, 0, -1), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(1, 0)),
            EndureInstancedVertex(pos: SIMD3<Float>(0, 2, 1), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.5, 1)),
        ]
        let indices: [UInt32] = [0, 1, 2]
        let asset = EndureInstancedAssetPayload(
            assetId: "tuft",
            vertices: verts.withUnsafeBytes { Data($0) },
            indices: indices.withUnsafeBytes { Data($0) },
            textureRGBA: nil,
            textureSize: nil,
            revision: 1
        )
        let lat = 37.3861
        let lng = -122.0839
        let nearBatch = EndureInstancedBatchPayload(
            batchKey: "veg:15/5268/12708:tuft",
            assetId: "tuft",
            instances: (0..<10).map { i in
                EndureInstanceInput(id: "t\(i)", latitude: lat, longitude: lng + Double(i) * 1e-6, maxDistanceMeters: 140)
            },
            revision: 1
        )
        let farBatch = EndureInstancedBatchPayload(
            batchKey: "veg:15/5270/12708:tuft",
            assetId: "tuft",
            instances: (0..<10).map { i in
                EndureInstanceInput(id: "f\(i)", latitude: lat, longitude: lng + 0.04 + Double(i) * 1e-6, maxDistanceMeters: 140)
            },
            revision: 1
        )
        source.snap = EndureWorldSnapshot(
            environment: .default,
            weather: .clear,
            textures: nil,
            buildingTiles: [:],
            hiddenBuildingOsmIds: [],
            highlightedBuildingSeed: -1,
            waterTiles: [:],
            instancedAssets: ["tuft": asset],
            instancedBatches: [nearBatch.batchKey: nearBatch, farBatch.batchKey: farBatch],
            kitPalettes: [:],
            kitModules: [:],
            kitTiles: [:],
            kitCpuPackBytes: 0,
            drapedRoutes: [],
            drapedRoutesRevision: 0,
            overlayVolumes: [],
            overlayVolumesRevision: 0,
            rasterOverlays: [],
            mvtRouteOverlays: [],
            mvtRouteOverlaysRevision: 0,
            mvtRouteTileStore: EndureMvtRouteTileStore(),
            userLocation: nil,
            isContinuousRenderingRequested: false,
            version: 1
        )

        func makeContext(zoom: Double, frameIndex: UInt64) -> FrameContext {
            let norm = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0,
                                                            longitude: lng * .pi / 180.0)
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
            let widePV = Matrix.scaleMatrix(sx: 1e-6, sy: 1e-6, sz: 1e-6)
            let matrices = FrameCameraMatrices(projectionView: widePV,
                                               view: matrix_identity_float4x4,
                                               screen: matrix_identity_float4x4)
            let diagnostics = FrameDiagnostics(frameIndex: frameIndex, frameDeltaTime: 1.0 / 60.0)
            let settings = ImmersiveMapSettings.day
            let services = FrameContextServices(diagnostics: diagnostics,
                                                settings: settings,
                                                baseColors: FrameBaseColors(settings.mapStyle.baseColors, atZoom: zoom),
                                                now: Date())
            let centerTile = Tile.containing(normalizedWorld: norm, zoom: 15)
            let visible = VisibleContentState(centerWorldMercator: norm,
                                              center: Center(tileX: Double(centerTile.x), tileY: Double(centerTile.y)),
                                              visibleTiles: [],
                                              tileZoomLevel: 15,
                                              coverageVersion: 1)
            return FrameContext(frameIndex: frameIndex,
                                time: Double(frameIndex) / 60.0,
                                deltaTime: 1.0 / 60.0,
                                drawSize: CGSize(width: 512, height: 512),
                                viewport: SIMD2<Float>(512, 512),
                                cameraMatrices: matrices,
                                cameraEye: SIMD3<Float>(0, 0, 10),
                                commandBuffer: nil,
                                services: services,
                                planningZoom: zoom,
                                resolvedPresentation: presentation,
                                visibleContent: visible,
                                diagnostics: diagnostics)
        }

        // Below small-scatter min_zoom (15.2) -> 0 draws, 0 allocations.
        subsystem.update(frameContext: makeContext(zoom: 14.8, frameIndex: 1))
        XCTAssertEqual(subsystem.preparedInstancedDrawCount, 0)
        XCTAssertEqual(subsystem.instancedBufferAllocationsTotal, 0)

        // At z=16.0 (share = 2^(16.0-18.4) ≈ 0.1895 -> ceil(10 * 0.1895) = 2 priority instances),
        // near tile builds its static quarter buffer ONCE (1 allocation); far tile early-outs.
        subsystem.update(frameContext: makeContext(zoom: 16.0, frameIndex: 2))
        XCTAssertEqual(subsystem.preparedInstancedDrawCount, 1)
        XCTAssertEqual(subsystem.preparedInstancedInstanceCount, 2)
        let allocsAfterBuild = subsystem.instancedBufferAllocationsTotal
        let rebuildsAfterBuild = subsystem.instancedBatchRebuildsTotal
        XCTAssertEqual(allocsAfterBuild, 2, "Each of the 2 uploaded tile batches allocates 1 static quarter buffer ONCE")
        XCTAssertEqual(rebuildsAfterBuild, 2, "Each of the 2 uploaded tile batches builds ONCE")

        // Zoom to 18.4 (100% density = 10 instances) and render 10 steady-state frames -> ZERO additional allocations or rebuilds!
        for f in UInt64(3)...UInt64(15) {
            subsystem.update(frameContext: makeContext(zoom: 18.4, frameIndex: f))
            XCTAssertEqual(subsystem.preparedInstancedDrawCount, 1, "Only near tile draws (1 draw call); far tile early-outs")
            XCTAssertEqual(subsystem.preparedInstancedInstanceCount, 10)
        }
        XCTAssertEqual(subsystem.instancedBufferAllocationsTotal, allocsAfterBuild,
                       "Steady-state per-tile instanced batches must perform ZERO per-frame MTLBuffer allocations")
        XCTAssertEqual(subsystem.instancedBatchRebuildsTotal, rebuildsAfterBuild,
                       "Steady-state per-tile instanced batches must perform ZERO per-frame buffer rebuilds")
    }

    func testStep2BUpstreamTreeQuarterRunsShareLodDedupAndZeroRebuilds() throws {
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropMinimumZoom, 14.0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropFullDensityZoom, 18.4)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropNearDetailZoom, 16.5)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropMaximumPerTile, 4000)

        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropDensityShare(maxDrawDistanceMeters: 250, zoom: 13.99), 0.0)
        let share159 = EndureWorldRenderSubsystem.tilePropDensityShare(maxDrawDistanceMeters: 250, zoom: 15.9)
        let share161 = EndureWorldRenderSubsystem.tilePropDensityShare(maxDrawDistanceMeters: 250, zoom: 16.1)
        let share164 = EndureWorldRenderSubsystem.tilePropDensityShare(maxDrawDistanceMeters: 250, zoom: 16.4)
        let share174 = EndureWorldRenderSubsystem.tilePropDensityShare(maxDrawDistanceMeters: 250, zoom: 17.4)
        let share184 = EndureWorldRenderSubsystem.tilePropDensityShare(maxDrawDistanceMeters: 250, zoom: 18.4)
        XCTAssertEqual(share159, Float(pow(2.0, 15.9 - 18.4)), accuracy: 1e-5)
        XCTAssertEqual(share161, Float(pow(2.0, 16.1 - 18.4)), accuracy: 1e-5)
        XCTAssertEqual(share164, 0.25, accuracy: 1e-5)
        XCTAssertEqual(share174, 0.5, accuracy: 1e-5)
        XCTAssertEqual(share184, 1.0, accuracy: 1e-5)
        XCTAssertGreaterThan(share161, share159)
        XCTAssertLessThan(share161 - share159, 0.12)

        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropDetailLevel(zoom: 16.49), 1)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropDetailLevel(zoom: 16.5), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDrawnCount(quarterLen: 100, share: share164), 25)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDrawnCount(quarterLen: 100, share: share174), 50)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDrawnCount(quarterLen: 100, share: 0.001), 1)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDrawnCount(quarterLen: 0, share: 1.0), 0)

        let parsed = EndureWorldRenderSubsystem.parseTilePropKey("tile_props:15/5268/12708:oak")
        XCTAssertEqual(parsed?.z, 15)
        XCTAssertEqual(parsed?.x, 5268)
        XCTAssertEqual(parsed?.y, 12708)
        XCTAssertNil(EndureWorldRenderSubsystem.parseTilePropKey("london_trees"))

        let tile = (z: 15, x: 5268, y: 12708)
        let center = EndureWorldRenderSubsystem.tileCenterGeo(z: tile.z, x: tile.x, y: tile.y)
        let raw4400: [EndureInstanceInput] = (0..<4400).map { i in
            let qx = (i & 1) == 0 ? -0.0004 : 0.0004
            let qy = (i & 2) == 0 ? 0.0004 : -0.0004
            return EndureInstanceInput(
                id: "t\(i)",
                latitude: center.lat + qy + Double(i / 4) * 1e-7,
                longitude: center.lng + qx + Double(i / 4) * 1e-7,
                maxDistanceMeters: 250
            )
        }
        let partitioned = EndureWorldRenderSubsystem.partitionAndSortTileQuarters(
            tile: tile,
            instances: raw4400,
            cap: EndureWorldRenderSubsystem.tilePropMaximumPerTile
        )
        XCTAssertEqual(partitioned.quarterStarts[4], 4000, "maximumPerTile=4000 enforced")
        for q in 0..<4 {
            XCTAssertEqual(partitioned.quarters[q].count, 1000)
            for j in 1..<partitioned.quarters[q].count {
                let p0 = EndureWorldRenderSubsystem.treeInstancePriority(
                    longitude: partitioned.quarters[q][j - 1].longitude,
                    latitude: partitioned.quarters[q][j - 1].latitude
                )
                let p1 = EndureWorldRenderSubsystem.treeInstancePriority(
                    longitude: partitioned.quarters[q][j].longitude,
                    latitude: partitioned.quarters[q][j].latitude
                )
                XCTAssertLessThanOrEqual(p0.0, p1.0)
            }
        }

        let device = try MetalTestEnvironment.requireDevice()
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let dDesc = MTLDepthStencilDescriptor()
        dDesc.depthCompareFunction = .always
        dDesc.isDepthWriteEnabled = false
        let dState = try XCTUnwrap(device.makeDepthStencilState(descriptor: dDesc))
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "Step2BShadowFallback")
        final class Step2BStubSource: EndureRenderSource, @unchecked Sendable {
            var snap: EndureWorldSnapshot?
            func currentEndureSnapshot() -> EndureWorldSnapshot? { snap }
            func reportGpuMemoryBytes(_ bytes: Int) {}
            func reportGpuStats(_ stats: EndureGpuStats) {}
            func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) {}
            func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)]) {}
            func recordPickFrameState(_ state: EndurePickFrameState) {}
            func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
            func requestOverlayFrame() {}
        }
        let source = Step2BStubSource()
        let subsystem = EndureWorldRenderSubsystem(
            device: device,
            source: source,
            resources: resources,
            depthDisabledState: dState,
            shadowMapTextureProvider: { nil },
            shadowFallbackTexture: shadowFallback
        )

        let verts: [EndureInstancedVertex] = [
            EndureInstancedVertex(pos: SIMD3(-1, 0, -1), normal: SIMD3(0, 1, 0), uv: SIMD2(0, 0), windFlex: 0),
            EndureInstancedVertex(pos: SIMD3( 1, 0, -1), normal: SIMD3(0, 1, 0), uv: SIMD2(1, 0), windFlex: 0),
            EndureInstancedVertex(pos: SIMD3( 1, 2,  1), normal: SIMD3(0, 1, 0), uv: SIMD2(1, 1), windFlex: 1),
            EndureInstancedVertex(pos: SIMD3(-1, 2,  1), normal: SIMD3(0, 1, 0), uv: SIMD2(0, 1), windFlex: 1),
        ]
        let lod0Idx: [UInt32] = [0, 1, 2, 0, 2, 3, 0, 1, 3, 1, 2, 3] // 4 tris
        let lod1Idx: [UInt32] = [0, 1, 2] // 1 tri
        let vData = verts.withUnsafeBytes { Data($0) }
        let lod0Data = lod0Idx.withUnsafeBytes { Data($0) }
        let lod1Data = lod1Idx.withUnsafeBytes { Data($0) }
        let palA = Data(repeating: 120, count: 16 * 16 * 4)
        let palB = Data(repeating: 200, count: 16 * 16 * 4)

        var assets: [String: EndureInstancedAssetPayload] = [:]
        for i in 0..<48 {
            assets["kit_\(i)"] = EndureInstancedAssetPayload(
                assetId: "kit_\(i)",
                vertices: vData,
                indices: lod0Data,
                textureRGBA: (i % 2 == 0) ? palA : palB,
                textureSize: (16, 16),
                revision: 1
            )
        }
        assets["oak"] = EndureInstancedAssetPayload(assetId: "oak", vertices: vData, indices: lod0Data, textureRGBA: palA, textureSize: (16, 16), revision: 1)
        assets["oak_lod1"] = EndureInstancedAssetPayload(assetId: "oak_lod1", vertices: vData, indices: lod1Data, textureRGBA: palA, textureSize: (16, 16), revision: 1)

        let instances: [EndureInstanceInput] = (0..<80).map { i in
            let qx = (i & 1) == 0 ? -0.0002 : 0.0002
            let qy = (i & 2) == 0 ? 0.0002 : -0.0002
            return EndureInstanceInput(
                id: "oak_\(i)",
                latitude: center.lat + qy + Double(i / 4) * 1e-6,
                longitude: center.lng + qx + Double(i / 4) * 1e-6,
                maxDistanceMeters: 250
            )
        }
        let tileBatch = EndureInstancedBatchPayload(
            batchKey: "tile_props:15/5268/12708:oak",
            assetId: "oak",
            instances: instances,
            revision: 1
        )
        source.snap = EndureWorldSnapshot(
            environment: .default,
            weather: .clear,
            textures: nil,
            buildingTiles: [:],
            hiddenBuildingOsmIds: [],
            highlightedBuildingSeed: -1,
            waterTiles: [:],
            instancedAssets: assets,
            instancedBatches: [tileBatch.batchKey: tileBatch],
            kitPalettes: [:],
            kitModules: [:],
            kitTiles: [:],
            kitCpuPackBytes: 0,
            drapedRoutes: [],
            drapedRoutesRevision: 0,
            overlayVolumes: [],
            overlayVolumesRevision: 0,
            rasterOverlays: [],
            mvtRouteOverlays: [],
            mvtRouteOverlaysRevision: 0,
            mvtRouteTileStore: EndureMvtRouteTileStore(),
            userLocation: nil,
            isContinuousRenderingRequested: false,
            version: 1
        )

        func makeCtx(lat: Double, lng: Double, zoom: Double, frameIndex: UInt64) -> FrameContext {
            let norm = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
            let cameraState = ImmersiveMapCameraState(centerWorldMercator: norm, zoom: zoom, bearing: 0, pitch: 0)
            let renderMapSize = pow(2.0, zoom) * 512.0
            let flatPan = SIMD2<Double>(1.0 - 2.0 * norm.x, 1.0 - 2.0 * norm.y)
            let flatState = FlatRenderState(pan: flatPan, renderMapSize: renderMapSize)
            let presentation = ResolvedPresentationState(
                semanticWorldState: SemanticWorldState(cameraState: cameraState),
                presentationState: ImmersiveMapPresentationState(transition: 1.0),
                renderNormalizationState: RenderNormalizationState(zoomScale: pow(2.0, zoom), globeRenderRadius: 1.0, flatRenderMapSize: renderMapSize),
                renderSurfaceMode: .flat,
                screenSpaceProjectionMode: .flat,
                globeRenderState: GlobeRenderState(pan: norm, renderRadius: 1.0, globeUniform: GlobeUniform(panX: 0, panY: 0, radius: 1, transition: 1)),
                flatRenderState: flatState
            )
            let widePV = Matrix.scaleMatrix(sx: 1e-6, sy: 1e-6, sz: 1e-6)
            let matrices = FrameCameraMatrices(projectionView: widePV, view: matrix_identity_float4x4, screen: matrix_identity_float4x4)
            let diagnostics = FrameDiagnostics(frameIndex: frameIndex, frameDeltaTime: 1.0 / 60.0)
            let settings = ImmersiveMapSettings.day
            let services = FrameContextServices(diagnostics: diagnostics, settings: settings, baseColors: FrameBaseColors(settings.mapStyle.baseColors, atZoom: zoom), now: Date())
            let centerTile = Tile.containing(normalizedWorld: norm, zoom: 15)
            let visible = VisibleContentState(centerWorldMercator: norm, center: Center(tileX: Double(centerTile.x), tileY: Double(centerTile.y)), visibleTiles: [], tileZoomLevel: 15, coverageVersion: 1)
            return FrameContext(frameIndex: frameIndex, time: Double(frameIndex) / 60.0, deltaTime: 1.0 / 60.0, drawSize: CGSize(width: 512, height: 512), viewport: SIMD2<Float>(512, 512), cameraMatrices: matrices, cameraEye: SIMD3<Float>(0, 0, 10), commandBuffer: nil, services: services, planningZoom: zoom, resolvedPresentation: presentation, visibleContent: visible, diagnostics: diagnostics)
        }

        // Below minimumZoom (14.0) -> 0 instances, 2 deduplicated textures across 50 assets
        subsystem.update(frameContext: makeCtx(lat: center.lat, lng: center.lng, zoom: 13.8, frameIndex: 1))
        XCTAssertEqual(subsystem.sharedInstancedTextureCount, 2, "48+2 meshes sharing 2 palettes must deduplicate to 2 Metal textures")
        XCTAssertEqual(subsystem.drawnInstancedPropCount, 0)
        XCTAssertEqual(subsystem.drawnInstancedTriangleCount, 0)

        // z15.9 -> detail 1 (_lod1: 1 tri/instance)
        subsystem.update(frameContext: makeCtx(lat: center.lat, lng: center.lng, zoom: 15.9, frameIndex: 2))
        let rebuildsAfterBuild = subsystem.instancedBatchRebuildsTotal
        XCTAssertEqual(rebuildsAfterBuild, 1)
        let drawn159 = subsystem.drawnInstancedPropCount
        XCTAssertGreaterThan(drawn159, 0)
        XCTAssertLessThan(drawn159, 80)
        XCTAssertEqual(subsystem.drawnInstancedTriangleCount, drawn159)

        // z16.4 -> detail 1 (_lod1), smoothly higher than z15.9
        subsystem.update(frameContext: makeCtx(lat: center.lat, lng: center.lng, zoom: 16.4, frameIndex: 3))
        let drawn164 = subsystem.drawnInstancedPropCount
        XCTAssertGreaterThan(drawn164, drawn159)
        XCTAssertLessThan(drawn164, 80)
        XCTAssertEqual(subsystem.drawnInstancedTriangleCount, drawn164)

        // z16.6 -> detail 0 (4 tris/instance), still thinned below fullDensityZoom (18.4)
        subsystem.update(frameContext: makeCtx(lat: center.lat, lng: center.lng, zoom: 16.6, frameIndex: 4))
        let drawn166 = subsystem.drawnInstancedPropCount
        XCTAssertGreaterThan(drawn166, drawn164)
        XCTAssertLessThan(drawn166, 80)
        XCTAssertEqual(subsystem.drawnInstancedTriangleCount, drawn166 * 4)

        // z18.4 -> detail 0 (4 tris/instance) at 100% density
        let ctx184 = makeCtx(lat: center.lat, lng: center.lng, zoom: 18.4, frameIndex: 5)
        subsystem.update(frameContext: ctx184)
        let drawn184 = subsystem.drawnInstancedPropCount
        XCTAssertEqual(drawn184, 80)
        XCTAssertEqual(subsystem.drawnInstancedTriangleCount, drawn184 * 4)

        // Static tile props must NEVER mark hasMovingShadowCasters = true on a static camera,
        // and must use _lod1 (1 tri/instance) for shadow passes even when world pass uses d0 (4 tris/instance)!
        func makeCtxWithShadows(lat: Double, lng: Double, zoom: Double, frameIndex: UInt64) -> FrameContext {
            let base = makeCtx(lat: lat, lng: lng, zoom: zoom, frameIndex: frameIndex)
            let wideShadowPV = Matrix.scaleMatrix(sx: 1e-6, sy: 1e-6, sz: 1e-6)
            let shadowState = ShadowFrameState(
                lightProjectionView: wideShadowPV,
                farLightProjectionView: wideShadowPV,
                shadowUniform: ShadowUniform.disabled,
                mapResolution: 2048
            )
            return FrameContext(
                frameIndex: frameIndex,
                time: base.time,
                deltaTime: base.deltaTime,
                drawSize: base.drawSize,
                viewport: base.viewport,
                cameraMatrices: base.cameraMatrices,
                cameraEye: base.cameraUniform.eye,
                commandBuffer: nil,
                services: base.services,
                planningZoom: zoom,
                resolvedPresentation: base.resolvedPresentation,
                visibleContent: base.visibleContent,
                shadowFrameState: shadowState,
                diagnostics: base.diagnostics
            )
        }
        let sCtx1 = makeCtxWithShadows(lat: center.lat, lng: center.lng, zoom: 18.4, frameIndex: 20)
        subsystem.update(frameContext: sCtx1)
        let sm1 = sCtx1.state[SceneModelFrameState.self]
        XCTAssertTrue(sm1.hasShadowCasters)
        XCTAssertFalse(sm1.hasMovingShadowCasters, "Static tile props must NOT invalidate shadow-map reuse")
        XCTAssertNotNil(sm1.endureShadowSignature)
        XCTAssertEqual(subsystem.drawnInstancedTriangleCount, 80 * 4, "World pass at z18.4 uses d0 (4 tris/inst)")
        XCTAssertEqual(subsystem.preparedInstancedNearShadowTriangleCount, 80, "Near shadow cascade uses _lod1 (1 tri/inst)")
        XCTAssertEqual(subsystem.preparedInstancedFarShadowTriangleCount, 0, "Static tile props never cast FarShadowCasters")

        let sCtx2 = makeCtxWithShadows(lat: center.lat, lng: center.lng, zoom: 18.4, frameIndex: 21)
        subsystem.update(frameContext: sCtx2)
        let sm2 = sCtx2.state[SceneModelFrameState.self]
        XCTAssertFalse(sm2.hasMovingShadowCasters)
        XCTAssertEqual(sm1.endureShadowSignature, sm2.endureShadowSignature,
                       "Static camera + static tile props must produce identical endureShadowSignature across frames")

        // Pan across 5 frames -> ZERO rebuilds!
        for step in 0..<5 {
            subsystem.update(frameContext: makeCtx(
                lat: center.lat + Double(step) * 1e-5,
                lng: center.lng + Double(step) * 1e-5,
                zoom: 18.4,
                frameIndex: UInt64(6 + step)
            ))
        }
        XCTAssertEqual(subsystem.instancedBatchRebuildsTotal, rebuildsAfterBuild,
                       "ZERO per-frame rebuilds across pan/zoom")
    }

    func testStep2BTightAABBQuarterCullingAcceptsOnScreenAndRejectsOffScreen() {
        // Orthographic clip matrix mapping [-100, 100] x [-100, 100] x [0, 100] -> NDC [-1, 1] x [-1, 1] x [0, 1].
        let pvTile = simd_float4x4(columns: (
            SIMD4<Float>(0.01, 0, 0, 0),
            SIMD4<Float>(0, 0.01, 0, 0),
            SIMD4<Float>(0, 0, 0.01, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
        let onMin = SIMD3<Float>(-20, -20, 0)
        let onMax = SIMD3<Float>(40, 40, 15)
        XCTAssertTrue(EndureWorldRenderSubsystem.isTileAABBVisibleInClip(pvTile: pvTile, aabbMin: onMin, aabbMax: onMax))
        XCTAssertTrue(EndureWorldRenderSubsystem.tileAABBWithinXYDistance(eyeLocal: SIMD3<Float>(0, 0, 50), aabbMin: onMin, aabbMax: onMax, maxDrawDistanceMeters: 600))

        // Off-screen to the right (x in [150, 350] => clip x > w).
        let offMin = SIMD3<Float>(150, -20, 0)
        let offMax = SIMD3<Float>(350, 40, 15)
        XCTAssertFalse(EndureWorldRenderSubsystem.isTileAABBVisibleInClip(pvTile: pvTile, aabbMin: offMin, aabbMax: offMax))

        // Distant quarter beyond 600 m XY distance.
        let farMin = SIMD3<Float>(700, -20, 0)
        let farMax = SIMD3<Float>(900, 40, 15)
        XCTAssertFalse(EndureWorldRenderSubsystem.tileAABBWithinXYDistance(eyeLocal: SIMD3<Float>(0, 0, 50), aabbMin: farMin, aabbMax: farMax, maxDrawDistanceMeters: 600))
        XCTAssertTrue(EndureWorldRenderSubsystem.tileAABBWithinXYDistance(eyeLocal: SIMD3<Float>(200, 0, 50), aabbMin: farMin, aabbMax: farMax, maxDrawDistanceMeters: 600))
    }

    func testG2PerQuarterDistanceAwareLODThresholdsAndAABBDistance() {
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropFullDetailZoom, 17.5)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterLod0MaxDistanceMeters, 180.0)

        // z < 16.5 -> always d1
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 14.0, quarterDistMeters: 0.0), 1)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 16.49, quarterDistMeters: 10.0), 1)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 16.49, quarterDistMeters: 500.0), 1)

        // 16.5 <= z < 17.5 -> d0 for <= 180 m center distance, d1 for > 180 m
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 16.5, quarterDistMeters: 0.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.0, quarterDistMeters: 120.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.0, quarterDistMeters: 180.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.0, quarterDistMeters: 180.01), 1)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.49, quarterDistMeters: 250.0), 1)

        // z >= 17.5 -> always d0 out to full draw distance
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.5, quarterDistMeters: 0.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.5, quarterDistMeters: 500.0), 0)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 18.5, quarterDistMeters: 600.0), 0)

        XCTAssertEqual(EndureWorldRenderSubsystem.tileAABBXYDistance(
            eyeLocal: SIMD3<Float>(0, 0, 50),
            aabbMin: SIMD3<Float>(-10, -10, 0),
            aabbMax: SIMD3<Float>(10, 10, 15)
        ), 0.0, accuracy: 1e-4)
        XCTAssertEqual(EndureWorldRenderSubsystem.tileAABBXYDistance(
            eyeLocal: SIMD3<Float>(0, 0, 50),
            aabbMin: SIMD3<Float>(180, 0, 0),
            aabbMax: SIMD3<Float>(220, 40, 15)
        ), 180.0, accuracy: 1e-4)
        // Quarter spanning [0..486, 0..486]: closest point is 0 m, center is (243, 243) -> ~343.65 m (> 180 m -> d1 at z17).
        XCTAssertEqual(EndureWorldRenderSubsystem.tileAABBXYDistance(
            eyeLocal: SIMD3<Float>(0, 0, 50),
            aabbMin: SIMD3<Float>(0, 0, 0),
            aabbMax: SIMD3<Float>(486, 486, 15)
        ), 0.0, accuracy: 1e-4)
        let centerDist = EndureWorldRenderSubsystem.tileAABBCenterXYDistance(
            eyeLocal: SIMD3<Float>(0, 0, 50),
            aabbMin: SIMD3<Float>(0, 0, 0),
            aabbMax: SIMD3<Float>(486, 486, 15)
        )
        XCTAssertEqual(centerDist, hypot(Float(243.0), Float(243.0)), accuracy: 1e-3)
        XCTAssertEqual(EndureWorldRenderSubsystem.tilePropQuarterDetailLevel(zoom: 17.0, quarterDistMeters: Double(centerDist)), 1)

        // Fix C1 low-groundcover shadow skip filter.
        XCTAssertTrue(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("bush_01"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("h4bp_bush_m_flat"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("itc1_Bush_01"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("h4bp_grass_s_flat"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("h4bp_flowers_01"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("tree_oak"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("h4bp_tree_oak_m_flat"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("tp_tree_pine_l"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("bench_park"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("lamp_street"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isLowGroundcoverAssetId("table_picnic"))
    }

    func testG3SelectiveUpstreamTreeSuppressionUncoveredSparseAndCHMCovered() {
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureTreeAssetId("tree_oak"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureTreeAssetId("h4bp_tree_oak_m_flat"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureTreeAssetId("tp_tree_pine_l"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("h4bp_bush_boxwood"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("grass_tuft_a"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("flower_bed"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("bench_park"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("table_picnic"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("chair_cafe"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("umbrella_patio"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureTreeAssetId("playground_slide"))

        func tilePointGeo(z: Int, x: Int, y: Int, tx: Double, ty: Double) -> (lng: Double, lat: Double) {
            let n = Double(1 << z)
            let nx = (Double(x) + tx / 4096.0) / n
            let ny = (Double(y) + 1.0 - ty / 4096.0) / n
            let lng = ImmersiveMapProjection.longitude(fromNormalizedWorldX: nx) * 180.0 / .pi
            let lat = ImmersiveMapProjection.latitude(fromNormalizedWorldY: ny) * 180.0 / .pi
            return (lng, lat)
        }

        let pSparse1 = tilePointGeo(z: 15, x: 5268, y: 12708, tx: 2048.0, ty: 2048.0)
        let pSparse2 = tilePointGeo(z: 15, x: 5268, y: 12708, tx: 3000.0, ty: 3000.0)
        let sparseBatch = [
            EndureInstanceInput(latitude: pSparse1.lat, longitude: pSparse1.lng),
            EndureInstanceInput(latitude: pSparse2.lat, longitude: pSparse2.lng),
        ]
        let chmBatch: [EndureInstanceInput] = (0..<35).map { i in
            let p = tilePointGeo(z: 15, x: 5269, y: 12708, tx: 500.0 + Double(i) * 80.0, ty: 1500.0)
            return EndureInstanceInput(latitude: p.lat, longitude: p.lng)
        }

        let (coveredZ15, sparseFps) = EndureWorldRenderSubsystem.buildEndureTreeSuppression(
            treeBatches: [sparseBatch, chmBatch]
        )
        XCTAssertTrue(coveredZ15.contains(Tile(x: 5269, y: 12708, z: 15)))
        XCTAssertFalse(coveredZ15.contains(Tile(x: 5268, y: 12708, z: 15)))
        XCTAssertFalse(coveredZ15.contains(Tile(x: 5267, y: 12710, z: 15)))
        XCTAssertEqual(sparseFps.count, 2)

        let suppression = EndureTreeSuppressionState(
            version: 1,
            coveredZ15Tiles: coveredZ15,
            sparseFootprints: sparseFps
        )
        let upstreamTrees = [
            TreeInstance(position: SIMD2<Float>(2048, 2048), height: 15, rotation: 0.1, tint: 0.5),
            TreeInstance(position: SIMD2<Float>(2064, 2048), height: 15, rotation: 0.2, tint: 0.5),
            TreeInstance(position: SIMD2<Float>(2500, 2048), height: 15, rotation: 0.3, tint: 0.5),
        ]
        let qstarts = [0, 0, 1, 1, 3]

        upstreamTrees.withUnsafeBufferPointer { buf in
            // Case 1: Uncovered tile (Rancho San Antonio, 0 Endure trees) -> 0 upstream trees suppressed!
            XCTAssertNil(suppression.filterTrees(buf, tile: Tile(x: 5267, y: 12710, z: 15), quarterStarts: qstarts))

            // Case 2: Sparse tile (2 Endure trees) -> only colliding trees within 8 m suppressed!
            let sparseResult = suppression.filterTrees(buf, tile: Tile(x: 5268, y: 12708, z: 15), quarterStarts: qstarts)
            XCTAssertNotNil(sparseResult)
            XCTAssertEqual(sparseResult?.trees.count, 1)
            XCTAssertEqual(sparseResult?.trees.first?.position.x, 2500)
            // Untouched at z14!
            XCTAssertNil(suppression.filterTrees(buf, tile: Tile(x: 2634, y: 6354, z: 14), quarterStarts: qstarts))

            // Case 3: CHM-covered z15 tile (SA, >= 30 Endure trees) -> suppressed at z >= 15, untouched at z14!
            XCTAssertTrue(suppression.isTileCovered(Tile(x: 5269, y: 12708, z: 15)))
            XCTAssertTrue(suppression.isTileCovered(Tile(x: 5269 * 2, y: 12708 * 2, z: 16)))
            XCTAssertFalse(suppression.isTileCovered(Tile(x: 2634, y: 6354, z: 14)))
            let chmZ15 = suppression.filterTrees(buf, tile: Tile(x: 5269, y: 12708, z: 15), quarterStarts: qstarts)
            XCTAssertEqual(chmZ15?.trees.count, 0)
            let chmZ16 = suppression.filterTrees(buf, tile: Tile(x: 5269 * 2, y: 12708 * 2, z: 16), quarterStarts: qstarts)
            XCTAssertEqual(chmZ16?.trees.count, 0)
            XCTAssertNil(suppression.filterTrees(buf, tile: Tile(x: 2634, y: 6354, z: 14), quarterStarts: qstarts))
        }
    }
}
