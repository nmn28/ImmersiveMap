// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

@testable import ImmersiveMap
import CoreGraphics
import ImageIO
import Metal
import Mvt
import MvtTestSupport
import PMTiles
import simd
import UniformTypeIdentifiers
import XCTest

final class Endure2DTests: XCTestCase {
    // MARK: - 1. EndureSpatialClusterer Tests (z10 Clustering vs z15 Unclustered)

    func testSpatialClustererClustersAtZ10AndUnclustersAtZ15() {
        // Three nearby points in Palo Alto (~200m apart) + one far point in San Francisco (~45km away)
        let points: [EndureClusterPoint] = [
            EndureClusterPoint(id: "p1", lng: -122.1610, lat: 37.4419),
            EndureClusterPoint(id: "p2", lng: -122.1600, lat: 37.4425),
            EndureClusterPoint(id: "p3", lng: -122.1620, lat: 37.4412),
            EndureClusterPoint(id: "sf", lng: -122.4194, lat: 37.7749)
        ]

        // At zoom 10 (default radiusPoints = 50, maxZoom = 14): p1/p2/p3 cluster together, sf stays solo.
        let z10 = EndureSpatialClusterer.cluster(points: points, zoom: 10.0)
        XCTAssertEqual(z10.count, 2, "Expected 1 cluster of 3 + 1 standalone point at z10")
        let cluster = try? XCTUnwrap(z10.first(where: \.isCluster))
        XCTAssertEqual(cluster?.count, 3)
        XCTAssertEqual(cluster?.memberIds, ["p1", "p2", "p3"])
        XCTAssertGreaterThan(cluster?.expansionZoom ?? 0, 10.0)
        XCTAssertLessThanOrEqual(cluster?.expansionZoom ?? 99, 15.0)
        let solo = z10.first(where: { !$0.isCluster })
        XCTAssertEqual(solo?.id, "sf")
        XCTAssertEqual(solo?.count, 1)
        XCTAssertEqual(solo?.memberIds, ["sf"])

        // Determinism: reversing input produces identical clusters.
        let z10Reversed = EndureSpatialClusterer.cluster(points: points.reversed(), zoom: 10.0)
        XCTAssertEqual(z10, z10Reversed)

        // At zoom 15 (> maxZoom 14.0): every point must be unclustered with exact coordinates.
        let z15 = EndureSpatialClusterer.cluster(points: points, zoom: 15.0)
        XCTAssertEqual(z15.count, 4)
        XCTAssertTrue(z15.allSatisfy { !$0.isCluster && $0.count == 1 })
        let sfAt15 = z15.first(where: { $0.id == "sf" })
        XCTAssertEqual(sfAt15?.lat ?? 0, 37.7749, accuracy: 1e-9)
        XCTAssertEqual(sfAt15?.lng ?? 0, -122.4194, accuracy: 1e-9)
    }

    // MARK: - 2. EndureRasterOverlay.metal Entry Points, LRU Cache, Opacity & Offscreen Render

    func testRasterOverlayShaderEntryPointsOpacityLRUAndOffscreenRender() throws {
        // Uniform layout parity (80B RasterOverlayUniforms from endure_raster_overlay.metal)
        XCTAssertEqual(MemoryLayout<EndureRasterOverlayUniforms>.stride, 80)
        XCTAssertEqual(MemoryLayout<EndureRasterOverlayUniforms>.alignment, 16)

        // Zoom-interpolated opacity math
        let cfg = EndureRasterOverlayConfig(
            id: "radar",
            urlTemplate: "https://example.com/{z}/{x}/{y}.png",
            minZoom: 0,
            maxZoom: 12,
            opacity: 0.8,
            fadeStartZoom: 10.0,
            fadeEndZoom: 14.0,
            visible: true
        )
        XCTAssertEqual(cfg.effectiveOpacity(atZoom: 8.0), 0.8, accuracy: 1e-5)
        XCTAssertEqual(cfg.effectiveOpacity(atZoom: 12.0), 0.4, accuracy: 1e-5)
        XCTAssertEqual(cfg.effectiveOpacity(atZoom: 14.0), 0.0, accuracy: 1e-5)
        XCTAssertEqual(cfg.resolvedURL(z: 5, x: 10, y: 12)?.absoluteString, "https://example.com/5/10/12.png")

        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Verify Naga-generated endure_raster_overlay.metal entry points exist in default.metallib
        XCTAssertNotNil(library.makeFunction(name: "endure_raster_overlay_vs_raster"))
        XCTAssertNotNil(library.makeFunction(name: "endure_raster_overlay_fs_raster"))

        // Verify 64-tile LRU eviction & PNG decoding
        let cache = EndureRasterTileTextureCache(maxEntries: 64)
        let sampleTex = EndureSharedResources.makeSolidRGBA8Texture(device: device, rgba: [40, 200, 120, 200], label: "Sample")
        for i in 0..<70 {
            let key = EndureRasterTileKey(overlayId: "radar", urlTemplate: "t", coord: EndureTileCoord(z: 5, x: i, y: 0))
            cache.insert(sampleTex, byteSize: 4, for: key)
        }
        XCTAssertEqual(cache.count, 64, "LRU texture cache must cap at 64 entries")
        let evictedKey = EndureRasterTileKey(overlayId: "radar", urlTemplate: "t", coord: EndureTileCoord(z: 5, x: 0, y: 0))
        let keptKey = EndureRasterTileKey(overlayId: "radar", urlTemplate: "t", coord: EndureTileCoord(z: 5, x: 69, y: 0))
        XCTAssertNil(cache.texture(for: evictedKey))
        XCTAssertNotNil(cache.texture(for: keptKey))

        // Verify PNG decode helper via ImageIO
        let pngData = try makeSolidPNGData(width: 4, height: 4, r: 0, g: 180, b: 255, a: 255)
        let decoded = try XCTUnwrap(EndureRasterTileTextureCache.decodeImageToRGBA8(pngData))
        XCTAssertEqual(decoded.width, 4)
        XCTAssertEqual(decoded.height, 4)
        XCTAssertEqual(decoded.rgba.count, 4 * 4 * 4)

        // Offscreen Metal render of EndureRasterOverlay pipeline
        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let depthDisabled = device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor())!

        let width = 64
        let height = 64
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
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let rasterTex = try XCTUnwrap(EndureSharedResources.makeRGBA8Texture(
            device: device,
            data: decoded.rgba,
            width: decoded.width,
            height: decoded.height,
            label: "TestRadarTile"
        ))

        let tileModel = simd_float4x4(columns: (
            SIMD4<Float>(1.0, 0, 0, 0),
            SIMD4<Float>(0, 1.0, 0, 0),
            SIMD4<Float>(0, 0, 1.0, 0),
            SIMD4<Float>(-0.5, -0.5, 0, 1)
        ))
        var uniforms = EndureRasterOverlayUniforms(
            projectionView: tileModel,
            opacity: 0.5,
            depthBias: 0,
            premultiplied: 1
        )

        let cmdBuf = try XCTUnwrap(queue.makeCommandBuffer())
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colorTex
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.depthAttachment.texture = depthTex
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.stencilAttachment.texture = depthTex
        pass.stencilAttachment.loadAction = .clear
        pass.stencilAttachment.storeAction = .dontCare

        let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: pass))
        enc.setRenderPipelineState(resources.rasterOverlayPipeline)
        enc.setDepthStencilState(depthDisabled)
        enc.setFrontFacing(.counterClockwise)
        enc.setCullMode(.none)
        enc.setVertexBuffer(resources.rasterQuadVertexBuffer, offset: 0, index: 0)
        enc.setVertexBytes(&uniforms, length: MemoryLayout<EndureRasterOverlayUniforms>.stride, index: 2)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<EndureRasterOverlayUniforms>.stride, index: 0)
        enc.setFragmentTexture(rasterTex, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        // Center pixel (32, 32) is inside [-0.5, 0.5] quad -> BGRA should be ~(127, 90, 0, 255)
        let centerIdx = (32 * width + 32) * 4
        XCTAssertGreaterThan(Int(pixels[centerIdx]), 80, "Blue channel must be alpha-blended")
        XCTAssertGreaterThan(Int(pixels[centerIdx + 1]), 50, "Green channel must be alpha-blended")
        // Corner pixel (2, 2) is outside [-0.5, 0.5] quad -> stays black
        let cornerIdx = (2 * width + 2) * 4
        XCTAssertEqual(pixels[cornerIdx], 0)
        XCTAssertEqual(pixels[cornerIdx + 1], 0)
    }

    // MARK: - 3. EndureMvtRouteOverlay Decode, Filtering, Glow & 44pt Tap Pick

    @MainActor
    func testMvtRouteOverlayDecodeFilterGlowAnd44PtPick() throws {
        // Encode a real MVT tile with two routes in source layer "routes":
        // - Route "route-run-1" (running) horizontally through tile center (y = 2048)
        // - Route "route-bike-2" (cycling) near top of tile (y = 512)
        let tileCoord = EndureTileCoord(z: 14, x: 2635, y: 6354)
        let runGeom = encodeMvtLineString([(512, 2048), (3584, 2048)])
        let bikeGeom = encodeMvtLineString([(512, 512), (3584, 512)])

        let layer = MvtLayerMessage(
            name: "routes",
            features: [
                MvtFeatureMessage(
                    id: 101,
                    tags: [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                    type: .linestring,
                    geometry: runGeom
                ),
                MvtFeatureMessage(
                    id: 202,
                    tags: [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11],
                    type: .linestring,
                    geometry: bikeGeom
                )
            ],
            keys: ["id", "activity_type", "username", "display_name", "distance_meters", "created_at"],
            values: [
                .string("route-run-1"), .string("running"), .string("nick"), .string("Nick N"), .double(8420.5), .string("2026-12-01T10:00:00Z"),
                .string("route-bike-2"), .string("cycling"), .string("alex"), .string("Alex R"), .double(42100.0), .string("2026-12-02T11:30:00Z")
            ],
            extent: 4096
        )
        let rawMvt = MvtTileMessage(layers: [layer]).serializedData()
        let gzippedMvt = try PMTilesGzip.deflate(rawMvt)

        // Decode both raw and gzipped MVT payloads
        let decodedRaw = try EndureMvtRouteTileStore.decodeTile(data: rawMvt, tile: tileCoord, sourceLayer: "routes")
        let decodedGzip = try EndureMvtRouteTileStore.decodeTile(data: gzippedMvt, tile: tileCoord, sourceLayer: "routes")
        XCTAssertEqual(decodedRaw, decodedGzip)
        XCTAssertEqual(decodedRaw.count, 2)
        XCTAssertEqual(decodedRaw[0].hit.id, "route-run-1")
        XCTAssertEqual(decodedRaw[0].hit.activityType, "running")
        XCTAssertEqual(decodedRaw[0].hit.username, "nick")
        XCTAssertEqual(decodedRaw[0].hit.displayName, "Nick N")
        XCTAssertEqual(decodedRaw[0].hit.distanceMeters ?? 0, 8420.5, accuracy: 1e-4)
        XCTAssertEqual(decodedRaw[0].hit.createdAt, "2026-12-01T10:00:00Z")

        // Attach via ImmersiveMapEndureController and verify selection glow + filtering + 44pt picking
        let controller = ImmersiveMapEndureController()
        controller.setMvtRouteOverlay(
            id: "community",
            urlTemplate: "https://martin.endure.test/routes/{z}/{x}/{y}",
            sourceLayer: "routes",
            minZoom: 10,
            maxZoom: 16,
            visible: true,
            filterActivityTypes: nil,
            selectedRouteIds: ["route-run-1"]
        )

        let key = EndureMvtTileKey(
            overlayId: "community",
            urlTemplate: "https://martin.endure.test/routes/{z}/{x}/{y}",
            sourceLayer: "routes",
            refreshNonce: 0,
            coord: tileCoord
        )
        // Insert into two tile keys to also verify deduplication across tiles!
        let neighborKey = EndureMvtTileKey(
            overlayId: "community",
            urlTemplate: "https://martin.endure.test/routes/{z}/{x}/{y}",
            sourceLayer: "routes",
            refreshNonce: 0,
            coord: EndureTileCoord(z: 14, x: 2636, y: 6354)
        )
        controller.mvtRouteTileStore.insertDecodedFeatures(decodedRaw, for: key)
        controller.mvtRouteTileStore.insertDecodedFeatures([decodedRaw[0]], for: neighborKey)

        // Verify white selection glow underlay is emitted before colored ribbon for selected route
        let snapshot = controller.snapshot()
        let overlayCfg = try XCTUnwrap(snapshot.mvtRouteOverlays.first)
        let builtRoutes = controller.mvtRouteTileStore.buildDrapedRoutes(for: overlayCfg, visibleTiles: [tileCoord], zoom: 14.0)
        XCTAssertEqual(builtRoutes.count, 3, "Selected route emits white glow underlay + colored line; unselected emits colored line")
        XCTAssertTrue(builtRoutes[0].id.hasSuffix(":glow"))
        XCTAssertEqual(builtRoutes[0].activeColor.x, 1.0, accuracy: 1e-4)
        XCTAssertEqual(builtRoutes[0].activeColor.y, 1.0, accuracy: 1e-4)
        XCTAssertEqual(builtRoutes[0].activeColor.z, 1.0, accuracy: 1e-4)

        // Center camera right on route-run-1's midpoint
        let midCoord = decodedRaw[0].polylines[0][0]
        let endCoord = decodedRaw[0].polylines[0][1]
        let centerLat = (midCoord.latitude + endCoord.latitude) * 0.5
        let centerLng = (midCoord.longitude + endCoord.longitude) * 0.5
        let renderMapSize = 1024.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: centerLat * .pi / 180.0, longitude: centerLng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let scale: Float = 16.0
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(scale, 0, 0, 0),
            SIMD4<Float>(0, scale, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(0, 0, 0.5, 1)
        ))
        controller.updatePickFrameState(EndurePickFrameState(
            projectionView: ortho,
            inverseProjectionView: ortho.inverse,
            cameraEyeWorld: SIMD3<Float>(0, 0, 10),
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            reliefDatumMetres: 0,
            reliefStrength: 0,
            reliefUnitsPerMetre: 0
        ))

        let viewport = CGSize(width: 200, height: 200)
        // Tap 15pt off center (inside 22pt radius = 44x44pt hit box)
        let hitsNear = controller.pickMvtRoutes(at: CGPoint(x: 100, y: 115), viewportSize: viewport, radiusPoints: 22.0)
        XCTAssertEqual(hitsNear.count, 1, "Duplicate route across tiles must be deduplicated")
        XCTAssertEqual(hitsNear.first?.id, "route-run-1")

        // Tap 40pt away (outside 22pt radius) -> miss
        let hitsFar = controller.pickMvtRoutes(at: CGPoint(x: 100, y: 140), viewportSize: viewport, radiusPoints: 22.0)
        XCTAssertTrue(hitsFar.isEmpty)

        // Filter out running -> pick must exclude route-run-1
        controller.setMvtRouteOverlay(
            id: "community",
            urlTemplate: "https://martin.endure.test/routes/{z}/{x}/{y}",
            sourceLayer: "routes",
            minZoom: 10,
            maxZoom: 16,
            visible: true,
            filterActivityTypes: ["cycling"],
            selectedRouteIds: []
        )
        let hitsFiltered = controller.pickMvtRoutes(at: CGPoint(x: 100, y: 100), viewportSize: viewport, radiusPoints: 22.0)
        XCTAssertTrue(hitsFiltered.isEmpty, "Filtered-out activity type must not be picked")

        // Refresh invalidates cache and bumps nonce
        controller.refreshMvtRouteOverlay(id: "community")
        XCTAssertNil(controller.mvtRouteTileStore.cachedFeatures(for: key))
    }

    // MARK: - 4. EndureMapStylePreset Generation Tests

    func testEndureMapStylePresetsPatchExactVerifiedColorsAndHideAncientLayers() throws {
        // Verify every preset builds cleanly from shipped style files
        for preset in EndureMapStylePreset.allCases {
            let settings = try preset.makeSettings()
            XCTAssertNotNil(settings.mapStyle.basemapTheme, "Preset \(preset) must produce a ProtomapsBasemapTheme")
        }

        // Light exact hex verification: earth #e2dfda, water #80deea, park #9cd3b4, buildings #cccccc, roads #ffffff/#ebebeb
        let lightTheme = try XCTUnwrap(try EndureMapStylePreset.light.makeSettings().mapStyle.basemapTheme)
        assertColor(lightTheme.layers.land, hex: 0xe2dfda)
        assertColor(lightTheme.layers.water, hex: 0x80deea)
        assertColor(lightTheme.layers.grass, hex: 0x9cd3b4)
        assertColor(lightTheme.features.buildingFillColor, hex: 0xcccccc)
        assertColor(lightTheme.layers.roads.motorway, hex: 0xffffff)
        assertColor(lightTheme.layers.roads.minor, hex: 0xebebeb)

        // Dark exact hex verification: earth #1a1d24, water #243447, grass/park #223b2c, buildings #262b36, roads #474747/#3d3d3d
        let darkTheme = try XCTUnwrap(try EndureMapStylePreset.dark.makeSettings().mapStyle.basemapTheme)
        assertColor(darkTheme.layers.land, hex: 0x1a1d24)
        assertColor(darkTheme.layers.water, hex: 0x243447)
        assertColor(darkTheme.layers.grass, hex: 0x223b2c)
        assertColor(darkTheme.layers.roads.marking, hex: 0x7c8290)
        assertColor(darkTheme.layers.roads.rail, hex: 0x525866)
        assertColor(darkTheme.features.buildingFillColor, hex: 0x262b36)
        assertColor(darkTheme.layers.roads.motorway, hex: 0x474747)
        assertColor(darkTheme.layers.roads.minor, hex: 0x3d3d3d)

        // Ancient Light: earth #efe5d2, water #c4d6dc, modern roads/buildings/POIs hidden
        let ancientLightTheme = try XCTUnwrap(try EndureMapStylePreset.ancientLight.makeSettings().mapStyle.basemapTheme)
        assertColor(ancientLightTheme.layers.land, hex: 0xefe5d2)
        assertColor(ancientLightTheme.layers.water, hex: 0xc4d6dc)
        XCTAssertFalse(ancientLightTheme.features.buildingExtrusion)
        XCTAssertEqual(ancientLightTheme.features.buildingFillColor.value(atZoom: 14).w, 0, accuracy: 1e-5)
        XCTAssertEqual(ancientLightTheme.roadMetrics.minimumTileZoom.motorway, 99)
        XCTAssertEqual(ancientLightTheme.layers.overviewRoads.maximumTileZoom, -1)
        XCTAssertEqual(ancientLightTheme.labelVisibility.poiMinimumZoom, 99)

        // Ancient Dark: earth #12151b, water #0a121a, modern roads/buildings/POIs hidden
        let ancientDarkTheme = try XCTUnwrap(try EndureMapStylePreset.ancientDark.makeSettings().mapStyle.basemapTheme)
        assertColor(ancientDarkTheme.layers.land, hex: 0x12151b)
        assertColor(ancientDarkTheme.layers.water, hex: 0x0a121a)
        XCTAssertFalse(ancientDarkTheme.features.buildingExtrusion)
        XCTAssertEqual(ancientDarkTheme.features.buildingFillColor.value(atZoom: 14).w, 0, accuracy: 1e-5)
        XCTAssertEqual(ancientDarkTheme.roadMetrics.minimumTileZoom.primary, 99)
        XCTAssertEqual(ancientDarkTheme.labelVisibility.poiMinimumZoom, 99)
    }

    // MARK: - 5. User Location Puck/Heading Offscreen Render + .onLongPress Modifier

    @MainActor
    func testUserLocationPuckRenderingAndOnLongPressModifier() throws {
        XCTAssertEqual(MemoryLayout<EndureUserLocationUniforms>.stride, 112)
        XCTAssertEqual(MemoryLayout<EndureUserLocationUniforms>.alignment, 16)

        // Verify public .onLongPress modifier signature compiles cleanly on ImmersiveMapView
        let mapView = ImmersiveMapView().onLongPress { _, _ in }
        XCTAssertNotNil(mapView)

        // Verify controller setUserLocation state
        let controller = ImmersiveMapEndureController()
        controller.setUserLocation(
            coordinate: GeoCoordinate(latitude: 37.422, longitude: -122.084),
            accuracyMeters: 25.0,
            headingDegrees: 0.0,
            visible: true
        )
        let snap = controller.snapshot()
        XCTAssertTrue(snap.hasRenderableContent)
        XCTAssertEqual(snap.userLocation?.accuracyMeters, 25.0)
        XCTAssertEqual(snap.userLocation?.headingDegrees, 0.0)

        // Offscreen Metal render test for accuracy circle + heading cone + white ring + Apple-blue dot
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        XCTAssertNotNil(library.makeFunction(name: "endureUserLocationVertex"))
        XCTAssertNotNil(library.makeFunction(name: "endureUserLocationFragment"))

        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let depthDisabled = device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor())!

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
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let appleBlue = SIMD3<Float>(0.0, 122.0 / 255.0, 1.0)
        let puckR: Float = 0.20
        let accR: Float = 0.75

        var accUniforms = EndureUserLocationUniforms(
            mvp: matrix_identity_float4x4,
            centerAndHalfExtent: SIMD4<Float>(0, 0, accR * 1.05, 0),
            radiiAndHeading: SIMD4<Float>(puckR, accR, 0, 1),
            colorAndMode: SIMD4<Float>(appleBlue.x, appleBlue.y, appleBlue.z, 0.0)
        )
        var puckUniforms = EndureUserLocationUniforms(
            mvp: matrix_identity_float4x4,
            centerAndHalfExtent: SIMD4<Float>(0, 0, puckR * 3.8, 0),
            radiiAndHeading: SIMD4<Float>(puckR, accR, 0, 1), // heading = 0 rad (due North, +Y -> top of image)
            colorAndMode: SIMD4<Float>(appleBlue.x, appleBlue.y, appleBlue.z, 1.0)
        )

        let cmdBuf = try XCTUnwrap(queue.makeCommandBuffer())
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colorTex
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.depthAttachment.texture = depthTex
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.stencilAttachment.texture = depthTex
        pass.stencilAttachment.loadAction = .clear
        pass.stencilAttachment.storeAction = .dontCare

        let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: pass))
        enc.setRenderPipelineState(resources.userLocationPipeline)
        enc.setDepthStencilState(depthDisabled)
        enc.setCullMode(.none)

        // Draw accuracy circle
        enc.setVertexBytes(&accUniforms, length: MemoryLayout<EndureUserLocationUniforms>.stride, index: 0)
        enc.setFragmentBytes(&accUniforms, length: MemoryLayout<EndureUserLocationUniforms>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)

        // Draw heading cone + white ring + blue dot
        enc.setVertexBytes(&puckUniforms, length: MemoryLayout<EndureUserLocationUniforms>.stride, index: 0)
        enc.setFragmentBytes(&puckUniforms, length: MemoryLayout<EndureUserLocationUniforms>.stride, index: 0)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
        enc.endEncoding()

        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)

        func bgra(x: Int, y: Int) -> (b: Int, g: Int, r: Int, a: Int) {
            let i = (y * width + x) * 4
            return (Int(pixels[i]), Int(pixels[i + 1]), Int(pixels[i + 2]), Int(pixels[i + 3]))
        }

        // 1) Center (64, 64): vivid Apple-blue dot (high B, mid G, ~0 R)
        let center = bgra(x: 64, y: 64)
        XCTAssertGreaterThan(center.b, 220, "Center dot must be vivid blue")
        XCTAssertGreaterThan(center.g, 100)
        XCTAssertLessThan(center.r, 20)

        // 2) White ring at r ≈ 0.86 * puckR (~11px right of center -> x=75, y=64): crisp white
        let ring = bgra(x: 75, y: 64)
        XCTAssertGreaterThan(ring.r, 220, "Outer ring must be crisp white")
        XCTAssertGreaterThan(ring.g, 220)
        XCTAssertGreaterThan(ring.b, 220)

        // 3) Heading cone due North (y=40, x=64) must be brighter blue than South (y=88, x=64)
        let northCone = bgra(x: 64, y: 40)
        let southAcc = bgra(x: 64, y: 88)
        XCTAssertGreaterThan(northCone.b, southAcc.b + 25, "North compass heading cone must glow brighter than south accuracy fill")
        XCTAssertGreaterThan(southAcc.b, 15, "Accuracy circle must render translucent blue fill")
    }

    // MARK: - Test Helpers

    private func assertColor(_ actual: ImmersiveMapRGBACurve, hex: UInt32, file: StaticString = #filePath, line: UInt = #line) {
        let color = actual.value(atZoom: 14)
        let er = Float((hex >> 16) & 0xFF) / 255.0
        let eg = Float((hex >> 8) & 0xFF) / 255.0
        let eb = Float(hex & 0xFF) / 255.0
        XCTAssertEqual(color.x, er, accuracy: 0.005, file: file, line: line)
        XCTAssertEqual(color.y, eg, accuracy: 0.005, file: file, line: line)
        XCTAssertEqual(color.z, eb, accuracy: 0.005, file: file, line: line)
    }

    private func encodeMvtLineString(_ points: [(Int32, Int32)]) -> [UInt32] {
        guard points.count >= 2 else { return [] }
        func zigZag(_ v: Int32) -> UInt32 {
            UInt32(bitPattern: (v << 1) ^ (v >> 31))
        }
        var out: [UInt32] = []
        // MoveTo(1)
        out.append((1 << 3) | 1)
        out.append(zigZag(points[0].0))
        out.append(zigZag(points[0].1))
        // LineTo(count - 1)
        out.append((UInt32(points.count - 1) << 3) | 2)
        var cx = points[0].0
        var cy = points[0].1
        for pt in points.dropFirst() {
            out.append(zigZag(pt.0 - cx))
            out.append(zigZag(pt.1 - cy))
            cx = pt.0
            cy = pt.1
        }
        return out
    }

    private func makeSolidPNGData(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8, a: UInt8) throws -> Data {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for i in stride(from: 0, to: bytes.count, by: 4) {
            bytes[i] = r
            bytes[i + 1] = g
            bytes[i + 2] = b
            bytes[i + 3] = a
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let cgImage: CGImage = try bytes.withUnsafeMutableBytes { raw in
            let ctx = try XCTUnwrap(CGContext(data: raw.baseAddress,
                                              width: width,
                                              height: height,
                                              bitsPerComponent: 8,
                                              bytesPerRow: width * 4,
                                              space: colorSpace,
                                              bitmapInfo: bitmapInfo))
            return try XCTUnwrap(ctx.makeImage())
        }
        let outData = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(outData, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return outData as Data
    }
}
