// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

@testable import ImmersiveMap
import CoreGraphics
import Foundation
import Metal
import QuartzCore
import simd
import XCTest
#if canImport(AppKit)
import AppKit
#endif

final class RenderOnDemandLifecycleMemoryTests: XCTestCase {
    private final class StubPinSource: PinRenderSource {
        var currentPinController: ImmersiveMapPinsController? { nil }
    }

    private final class StubAnnotationSource: AnnotationRenderSource {
        var currentAnnotationProjectionInput: AnnotationProjectionInput { .empty }
    }

    @MainActor
    private final class StubSceneModelSource: @preconcurrency SceneModelRenderSource, SceneModelSelectionSource {
        var currentSceneModelsController: ImmersiveMapSceneModelsController? { nil }
        func model(id: UInt64) -> ImmersiveMapSceneModel? { nil }
    }

    // MARK: - Brief 2 Item 2: 3-Tier Render on Demand (30 s Idle at Fayette Arms)

    @MainActor
    func testFayetteArms30SecondIdleBeforeVsAfter() {
        let config = ImmersiveMapSettings.RenderLoopSettings(
            forceContinuousRendering: false,
            interactionFramesPerSecond: 60,
            labelFadeFramesPerSecond: 30
        )
        let renderRuntime = ImmersiveMapRenderRuntime(configuration: config)
        let viewportRuntime = ImmersiveMapViewportRuntime()
        let sceneModelSelection = SceneModelSelection(source: StubSceneModelSource())
        let endureRuntime = ImmersiveMapEndureRuntime()
        let controller = ImmersiveMapEndureController()

        endureRuntime.attachController(controller,
                                       renderRuntime: renderRuntime,
                                       viewportRuntime: viewportRuntime,
                                       sceneModelSelection: sceneModelSelection)

        // Fayette Arms (lat 37.8044, lng -122.2712): water tiles + cloudCover > 0.01 + wind-flexed trees.
        let waterVerts = [
            EndureWaterVertex(pos: SIMD3<Float>(0, 0, 0), materialId: 16),
            EndureWaterVertex(pos: SIMD3<Float>(10, 0, 0), materialId: 16),
            EndureWaterVertex(pos: SIMD3<Float>(0, 0, 10), materialId: 16)
        ]
        let waterIndices: [UInt32] = [0, 1, 2]
        controller.upsertGroundWaterTile(
            key: "15/5254/12661",
            tileLat: 37.8044,
            tileLng: -122.2712,
            vertices: waterVerts.withUnsafeBytes { Data($0) },
            indices: waterIndices.withUnsafeBytes { Data($0) },
            bodyTypes: ["bay"]
        )
        controller.setWeather(EndureWeatherSettings(cloudCover: 0.35, windSpeedMps: 6.0))
        controller.setInstancedBatch(
            batchKey: "fayette_wind_trees",
            assetId: "oak",
            instances: [
                EndureInstanceInput(id: "oak-1",
                                    latitude: 37.8044,
                                    longitude: -122.2712,
                                    hasWindFlex: true)
            ]
        )

        // Verify snapshot distinguishes ambient effects from explicit full-rate continuous rendering.
        let snapshot = controller.snapshot()
        XCTAssertTrue(snapshot.hasAmbientAnimatedEffects, "Water + clouds + wind batch must register as ambient effects")
        XCTAssertFalse(snapshot.needsContinuousRendering, "Ambient effects must NOT demand full-rate continuous rendering")

        // Verify full-rate tier (60/120 fps) during active gestures, camera animation, avatar, and tile fade-in.
        let pacing = RenderLoopPacing(configuration: config)
        pacing.setRenderingActivity(.endureAmbientEffects, isActive: true, at: 0.0)

        pacing.setRenderingActivity(.interaction, isActive: true, at: 0.0)
        XCTAssertEqual(pacing.currentTier, .fullRate)
        XCTAssertEqual(pacing.targetFramesPerSecond, 60)
        XCTAssertTrue(pacing.allowsFrameRateHeadroom)
        pacing.setRenderingActivity(.interaction, isActive: false, at: 0.0)

        pacing.setRenderingActivity(.cameraAnimation, isActive: true, at: 0.0)
        XCTAssertEqual(pacing.currentTier, .fullRate)
        XCTAssertEqual(pacing.targetFramesPerSecond, 60)
        pacing.setRenderingActivity(.cameraAnimation, isActive: false, at: 0.0)

        pacing.setRenderingActivity(.endureContinuous, isActive: true, at: 0.0)
        XCTAssertEqual(pacing.currentTier, .fullRate)
        XCTAssertEqual(pacing.targetFramesPerSecond, 60)
        pacing.setRenderingActivity(.endureContinuous, isActive: false, at: 0.0)

        pacing.setRenderingActivity(.extrusionRise, isActive: true, at: 0.0)
        XCTAssertEqual(pacing.currentTier, .fullRate)
        XCTAssertEqual(pacing.targetFramesPerSecond, 60)
        pacing.setRenderingActivity(.extrusionRise, isActive: false, at: 0.0)

        // Confirm live controller runtime transitioned to idleAmbient (20 fps) after consuming initial frame.
        let runtimePolicy = renderRuntime.policyState()
        XCTAssertTrue(runtimePolicy.hasAmbientEffects)
        XCTAssertFalse(runtimePolicy.activeReasons.contains("endure continuous"))

        // Simulate 30 seconds of idle at Fayette Arms (display vsyncs at 60 Hz, 1800 vsync opportunities).
        // BEFORE: water/clouds/wind set `.endureContinuous` -> 60 fps forever -> 1,800 frames over 30 s.
        let beforeFramesPerSecond = 60.0
        let totalIdleSeconds = 30.0
        let beforeTotalFrames = Int(beforeFramesPerSecond * totalIdleSeconds)
        let beforeAfter10sFps = 60.0

        // AFTER: 3-tier Render on Demand.
        let idlePacing = RenderLoopPacing(configuration: config)
        idlePacing.setRenderingActivity(.endureAmbientEffects, isActive: true, at: 0.0)
        XCTAssertEqual(idlePacing.currentTier, .idleAmbient)
        XCTAssertEqual(idlePacing.targetFramesPerSecond, 20)
        XCTAssertFalse(idlePacing.allowsFrameRateHeadroom)
        XCTAssertFalse(idlePacing.shouldPauseDisplayLink)

        var afterTotalFrames = 0
        var afterFirst10sFrames = 0
        var afterLast20sFrames = 0
        var nextScheduledTick: Double = 0.0
        let totalVsyncs = 1800 // 30 s * 60 Hz

        for vsyncIndex in 0..<totalVsyncs {
            let now = Double(vsyncIndex) / 60.0
            idlePacing.advance(at: now)
            // Emulate RenderFrameEngine reporting no active fade/rise/animation on every frame
            // (must NOT reset the 10-second idle clock).
            idlePacing.setRenderingActivity(.labelFade, isActive: false, at: now)
            idlePacing.setRenderingActivity(.extrusionRise, isActive: false, at: now)
            idlePacing.setRenderingActivity(.animatedZoom, isActive: false, at: now)

            if idlePacing.shouldPauseDisplayLink {
                continue
            }
            let fps = max(1, idlePacing.targetFramesPerSecond)
            if now + 1e-9 >= nextScheduledTick {
                afterTotalFrames += 1
                if now < 10.0 {
                    afterFirst10sFrames += 1
                } else {
                    afterLast20sFrames += 1
                }
                nextScheduledTick = now + (1.0 / Double(fps))
            }
        }

        // Verify exact 10 s pause state and 30 s frame counts.
        idlePacing.advance(at: 10.0)
        let pausedPolicy = idlePacing.policyState(at: 30.0)
        XCTAssertEqual(pausedPolicy.tier, .paused)
        XCTAssertTrue(pausedPolicy.isPaused)
        XCTAssertTrue(pausedPolicy.isAmbientIdlePaused)
        XCTAssertEqual(pausedPolicy.preferredFramesPerSecond, 0)

        XCTAssertEqual(beforeTotalFrames, 1800)
        XCTAssertEqual(afterFirst10sFrames, 200, "0-10 s idle at 20 fps must render exactly 200 frames")
        XCTAssertEqual(afterLast20sFrames, 0, "10-30 s idle after 10 s timeout must render exactly 0 frames")
        XCTAssertEqual(afterTotalFrames, 200)

        let afterAvg30sFps = Double(afterTotalFrames) / totalIdleSeconds
        let afterPost10sFps = Double(afterLast20sFrames) / 20.0
        XCTAssertEqual(afterAvg30sFps, 200.0 / 30.0, accuracy: 1e-6)
        XCTAssertEqual(afterPost10sFps, 0.0, accuracy: 1e-6)

        print(String(format: """
        [Fayette Arms 30s Idle Benchmark]
        BEFORE (continuous 60 fps): %d GPU frames over 30s | avg %.2f fps | after 10s: %.2f fps
        AFTER  (3-tier 20->0 fps):  %d GPU frames over 30s (0-10s: %d frames @ 20 fps, 10-30s: %d frames @ 0 fps) | avg %.2f fps | after 10s: %.2f fps
        """,
                     beforeTotalFrames, beforeFramesPerSecond, beforeAfter10sFps,
                     afterTotalFrames, afterFirst10sFrames, afterLast20sFrames,
                     afterAvg30sFps, afterPost10sFps))

        // Verify wake-up from 10 s idle pause on every wake trigger.
        // 1) User gesture
        idlePacing.setRenderingActivity(.interaction, isActive: true, at: 35.0)
        XCTAssertEqual(idlePacing.currentTier, .fullRate)
        XCTAssertFalse(idlePacing.shouldPauseDisplayLink)
        XCTAssertEqual(idlePacing.targetFramesPerSecond, 60)
        idlePacing.setRenderingActivity(.interaction, isActive: false, at: 36.0)
        XCTAssertEqual(idlePacing.currentTier, .idleAmbient)
        XCTAssertEqual(idlePacing.targetFramesPerSecond, 20)

        // Return to idle pause at t=46s, then wake via tile arrival.
        idlePacing.advance(at: 46.0)
        XCTAssertEqual(idlePacing.currentTier, .paused)
        idlePacing.requestOneFrame(reason: .tileAvailable, at: 50.0)
        XCTAssertFalse(idlePacing.shouldPauseDisplayLink)
        XCTAssertFalse(idlePacing.isAmbientIdlePaused)
        idlePacing.consumeOneFrameRequest()
        XCTAssertEqual(idlePacing.currentTier, .idleAmbient)
        XCTAssertEqual(idlePacing.targetFramesPerSecond, 20)

        // Return to idle pause at t=60s, then wake via camera change.
        idlePacing.advance(at: 60.0)
        XCTAssertEqual(idlePacing.currentTier, .paused)
        idlePacing.noteExternalCameraDrive(at: 65.0)
        XCTAssertEqual(idlePacing.currentTier, .fullRate)
        XCTAssertEqual(idlePacing.targetFramesPerSecond, 60)

        // Return to idle pause at t=76s, then wake via explicit render request.
        idlePacing.advance(at: 76.0)
        XCTAssertEqual(idlePacing.currentTier, .paused)
        idlePacing.requestOneFrame(reason: .externalStateChanged, at: 80.0)
        XCTAssertFalse(idlePacing.shouldPauseDisplayLink)
        idlePacing.consumeOneFrameRequest()
        XCTAssertEqual(idlePacing.currentTier, .idleAmbient)

        // Return to idle pause at t=90s, then cycle inactive -> active.
        idlePacing.advance(at: 90.0)
        XCTAssertEqual(idlePacing.currentTier, .paused)
        idlePacing.setAppActive(false, at: 91.0)
        XCTAssertTrue(idlePacing.shouldPauseDisplayLink)
        idlePacing.setAppActive(true, at: 95.0)
        XCTAssertEqual(idlePacing.currentTier, .idleAmbient)
        XCTAssertFalse(idlePacing.shouldPauseDisplayLink)

        endureRuntime.detachController(renderRuntime: renderRuntime)
    }

    // MARK: - Brief 2 Item 3: Metal Lifecycle Guard (scenePhase == .inactive)

    @MainActor
    func testInactiveLifecycleGuardStopsMetalCommandBuffersAndResumesOnActive() async throws {
        let device = try MetalTestEnvironment.requireDevice()
        let settings = FixtureTiles.tilelessSettings()
        let clock = RenderFrameScriptedClock()
        let eventSink = VideoExportRenderEventSink()
        let renderCamera = FrameCameraStateResolver(settings: settings)
        let presentation = MapPresentationStateController(settings: settings)
        let layer = CAMetalLayer()

        let engine = try RenderFrameEngine(layer: layer,
                                           pinSource: StubPinSource(),
                                           annotationSource: StubAnnotationSource(),
                                           sceneModelSource: StubSceneModelSource(),
                                           styleRuntime: MapStyleRuntime(settings: settings),
                                           settings: settings,
                                           renderCamera: renderCamera,
                                           presentationStateResolver: presentation,
                                           eventSink: eventSink,
                                           tileTraceRecorder: TileTraceRecorder(),
                                           baseLabelTraceRecorder: BaseLabelTraceRecorder(),
                                           clock: clock)

        let renderRuntime = ImmersiveMapRenderRuntime(configuration: settings.renderLoop)
        renderRuntime.attachRenderer(engine)

        let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                                                               width: 64,
                                                               height: 64,
                                                               mipmapped: false)
        texDesc.usage = [.renderTarget, .shaderRead]
        texDesc.storageMode = .shared
        let texture = try XCTUnwrap(device.makeTexture(descriptor: texDesc))

        // 1) Active state: frame submits a Metal command buffer and increments submittedFrameCount.
        XCTAssertTrue(engine.isAppActive)
        XCTAssertTrue(renderRuntime.isAppActive)
        let activeRendered = await renderOneOffscreenFrame(engine: engine, texture: texture, clock: clock, time: 0.0)
        XCTAssertTrue(activeRendered, "Active engine must submit a Metal command buffer")
        XCTAssertEqual(engine.submittedFrameCount, 1)

        // 2) Transition to .inactive: pauseRenderingForInactive() immediately pauses display link
        //    even if gestures, continuous rendering, and pending frame requests are all active.
        renderRuntime.setInteractionRenderingActive(true)
        renderRuntime.setEndureContinuousRenderingActive(true)
        renderRuntime.requestFrame(reason: .externalStateChanged)
        renderRuntime.pauseRenderingForInactive()

        let inactiveDiagnostics = renderRuntime.diagnostics()
        XCTAssertFalse(inactiveDiagnostics.renderLoopPolicy.isAppActive)
        XCTAssertTrue(inactiveDiagnostics.renderLoopPolicy.isPaused)
        XCTAssertEqual(inactiveDiagnostics.renderLoopPolicy.tier, .paused)
        XCTAssertEqual(inactiveDiagnostics.renderLoopPolicy.preferredFramesPerSecond, 0)
        XCTAssertFalse(renderRuntime.beginFrame(), "Display link tick must short-circuit while inactive")
        XCTAssertFalse(engine.isAppActive)

        // Attempt 10 draws while inactive -> ZERO Metal command buffers created or submitted!
        let submittedBeforeInactive = engine.submittedFrameCount
        for idx in 1...10 {
            let didSubmit = await renderOneOffscreenFrame(engine: engine,
                                                          texture: texture,
                                                          clock: clock,
                                                          time: Double(idx) / 60.0)
            XCTAssertFalse(didSubmit, "Draw #\(idx) while inactive must short-circuit before creating a command buffer")
            XCTAssertTrue(engine.currentDiagnostics?.skipReasons.contains(.appInactive) == true)
        }
        let submittedDuringInactive = engine.submittedFrameCount - submittedBeforeInactive
        XCTAssertEqual(submittedDuringInactive, 0, "Exactly 0 Metal command buffers may be submitted while inactive")

        // 3) Transition back to .active: resumes cleanly and submits Metal command buffers again.
        renderRuntime.setAppActive(true)
        XCTAssertTrue(renderRuntime.isAppActive)
        XCTAssertFalse(renderRuntime.isPaused)
        XCTAssertTrue(engine.isAppActive)

        let resumedRendered = await renderOneOffscreenFrame(engine: engine, texture: texture, clock: clock, time: 1.0)
        XCTAssertTrue(resumedRendered, "Engine must resume submitting Metal command buffers on .active")
        XCTAssertEqual(engine.submittedFrameCount, 2)

        #if os(macOS)
        // 4) Verify platform host view subscribes to NSApplication.willResignActiveNotification
        //    and didBecomeActiveNotification as a belt-and-suspenders lifecycle guard.
        let hostView = ImmersiveMapNSView(frame: NSRect(x: 0, y: 0, width: 128, height: 128),
                                          settings: settings)
        hostView.renderRuntime.setEndureContinuousRenderingActive(true)
        XCTAssertTrue(hostView.renderDiagnostics().renderLoopPolicy.isAppActive)
        XCTAssertFalse(hostView.renderDiagnostics().renderLoopPolicy.isPaused)

        NotificationCenter.default.post(name: NSApplication.willResignActiveNotification, object: nil)
        let afterResign = hostView.renderDiagnostics().renderLoopPolicy
        XCTAssertFalse(afterResign.isAppActive, "willResignActive must mark host view inactive immediately")
        XCTAssertTrue(afterResign.isPaused, "willResignActive must pause display link immediately")
        XCTAssertEqual(afterResign.preferredFramesPerSecond, 0)

        NotificationCenter.default.post(name: NSApplication.didBecomeActiveNotification, object: nil)
        let afterBecomeActive = hostView.renderDiagnostics().renderLoopPolicy
        XCTAssertTrue(afterBecomeActive.isAppActive, "didBecomeActive must restore active state")
        XCTAssertFalse(afterBecomeActive.isPaused, "didBecomeActive must resume display link")

        hostView.dismantleForReuse()
        ImmersiveMapHostViewPool.shared.drain()
        #endif

        engine.prepareForDiscard()
    }

    // MARK: - Brief 2 Item 4: 10x Create/Teardown GPU Buffer & Texture Memory Counter Check

    @MainActor
    func testTenCycleCreateTeardownGPUBufferAndTextureMemoryReturnsToBaseline() async throws {
        let device = try MetalTestEnvironment.requireDevice()
        let settings = FixtureTiles.tilelessSettings()

        let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                                                               width: 64,
                                                               height: 64,
                                                               mipmapped: false)
        texDesc.usage = [.renderTarget, .shaderRead]
        texDesc.storageMode = .shared
        let renderTarget = try XCTUnwrap(device.makeTexture(descriptor: texDesc))

        // Synthetic Fayette Arms payloads reused across 10 create/teardown cycles.
        let paletteRGBA = Data(repeating: 0xAA, count: 64 * 64 * 4)   // 16,384 B
        let facadeRGBA = Data(repeating: 0x55, count: 128 * 128 * 4)  // 65,536 B
        let propTexRGBA = Data(repeating: 0xCC, count: 32 * 32 * 4)   // 4,096 B
        let kitPalRGBA = Data(repeating: 0xEE, count: 64 * 64 * 4)    // 16,384 B

        let bldgVerts: [EndureBuildingVertex] = (0..<24).map { i in
            EndureBuildingVertex(
                pos: SIMD3<Float>(Float(i), 0, Float(i % 6)),
                normal: SIMD3<Float>(0, 1, 0),
                uv: SIMD2<Float>(0, 1),
                wallUv: SIMD2<Float>(0, 1),
                seedFacade: SIMD4<Float>(0.42, 1.0, 3.2, 0.0)
            )
        }
        let bldgIndices: [UInt32] = Array(0..<24)
        let contactIndices: [UInt32] = [0, 1, 2, 3, 4, 5]

        let waterVerts: [EndureWaterVertex] = [
            EndureWaterVertex(pos: SIMD3<Float>(0, 0, 0), materialId: 16),
            EndureWaterVertex(pos: SIMD3<Float>(25, 0, 0), materialId: 16),
            EndureWaterVertex(pos: SIMD3<Float>(25, 0, 25), materialId: 16),
            EndureWaterVertex(pos: SIMD3<Float>(0, 0, 25), materialId: 16)
        ]
        let waterIndices: [UInt32] = [0, 1, 2, 0, 2, 3]

        let propVerts: [EndureInstancedVertex] = [
            EndureInstancedVertex(pos: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0, 0), windFlex: 1.0),
            EndureInstancedVertex(pos: SIMD3<Float>(1, 4, 0), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(1, 0), windFlex: 1.0),
            EndureInstancedVertex(pos: SIMD3<Float>(0, 4, 1), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0, 1), windFlex: 1.0)
        ]
        let propIndices: [UInt32] = [0, 1, 2]

        let kitVerts: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0, 0)),
            EndureKitVertex(pos: SIMD3<Float>(4, 0, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(1, 0)),
            EndureKitVertex(pos: SIMD3<Float>(4, 4, 8), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(1, 1))
        ]
        let kitStdIndices: [UInt32] = [0, 1, 2]
        let kitInstances: [EndureKitTileInstance] = [
            EndureKitTileInstance(
                row0: SIMD4<Float>(1, 0, 0, 10),
                row1: SIMD4<Float>(0, 1, 0, 10),
                row2: SIMD4<Float>(0, 0, 1, 0),
                flags: 0,
                seed: 0.25
            )
        ]
        let kitRanges: [EndureKitTileRange] = [
            EndureKitTileRange(moduleKey: "kit_house_a", firstInstance: 0, instanceCount: 1)
        ]

        var tableLines: [String] = [
            "[10x Create/Teardown GPU Buffer & Texture Memory Check]",
            "Cycle | Peak GPU B | Peak Bufs (B)      | Peak Tex (B)       | Peak Tiles | Post-TD GPU B | Post-TD Bufs | Post-TD Tex | Post-TD Tiles | Dealloc"
        ]

        var firstPeakBytes: Int?

        for cycle in 1...10 {
            weak var weakEngine: RenderFrameEngine?
            weak var weakController: ImmersiveMapEndureController?

            var peakCounters = ImmersiveMapGPUMemoryCounters.zero
            var postTeardownCounters = ImmersiveMapGPUMemoryCounters.zero

            do {
                let renderRuntime = ImmersiveMapRenderRuntime(configuration: settings.renderLoop)
                let viewportRuntime = ImmersiveMapViewportRuntime()
                let sceneModelSelection = SceneModelSelection(source: StubSceneModelSource())
                let endureRuntime = ImmersiveMapEndureRuntime()
                let controller = ImmersiveMapEndureController()
                weakController = controller

                endureRuntime.attachController(controller,
                                               renderRuntime: renderRuntime,
                                               viewportRuntime: viewportRuntime,
                                               sceneModelSelection: sceneModelSelection)

                let clock = RenderFrameScriptedClock()
                let eventSink = VideoExportRenderEventSink()
                let renderCamera = FrameCameraStateResolver(settings: settings)
                renderCamera.setCameraPosition(ImmersiveMapCameraPosition(latitudeDegrees: 37.8044,
                                                                          longitudeDegrees: -122.2712,
                                                                          zoom: 16.0))
                let presentation = MapPresentationStateController(settings: settings)
                let layer = CAMetalLayer()

                let engine = try RenderFrameEngine(layer: layer,
                                                   pinSource: StubPinSource(),
                                                   annotationSource: StubAnnotationSource(),
                                                   sceneModelSource: StubSceneModelSource(),
                                                   endureSource: endureRuntime,
                                                   styleRuntime: MapStyleRuntime(settings: settings),
                                                   settings: settings,
                                                   renderCamera: renderCamera,
                                                   presentationStateResolver: presentation,
                                                   eventSink: eventSink,
                                                   tileTraceRecorder: TileTraceRecorder(),
                                                   baseLabelTraceRecorder: BaseLabelTraceRecorder(),
                                                   clock: clock)
                weakEngine = engine
                renderRuntime.attachRenderer(engine)

                // Populate buildings, water, props, kit palettes/modules/tiles, routes, volumes.
                controller.setProceduralBuildingTextures(paletteRGBA: paletteRGBA,
                                                         paletteSize: (64, 64),
                                                         facadeAtlasRGBA: facadeRGBA,
                                                         facadeSize: (128, 128))
                for t in 0..<2 {
                    controller.upsertProceduralBuildingTile(
                        key: "15/5254/\(12661 + t)",
                        tileZ: 15,
                        tileX: 5254,
                        tileY: 12661 + t,
                        tileLat: 37.8044,
                        tileLng: -122.2712,
                        vertices: bldgVerts.withUnsafeBytes { Data($0) },
                        opaqueIndices: bldgIndices.withUnsafeBytes { Data($0) },
                        contactIndices: contactIndices.withUnsafeBytes { Data($0) },
                        buildingPickSpans: []
                    )
                    controller.upsertGroundWaterTile(
                        key: "water_\(t)",
                        tileLat: 37.8044,
                        tileLng: -122.2712,
                        vertices: waterVerts.withUnsafeBytes { Data($0) },
                        indices: waterIndices.withUnsafeBytes { Data($0) },
                        bodyTypes: ["lake"]
                    )
                }
                controller.registerInstancedAsset(assetId: "oak",
                                                  vertices: propVerts.withUnsafeBytes { Data($0) },
                                                  indices: propIndices.withUnsafeBytes { Data($0) },
                                                  textureRGBA: propTexRGBA,
                                                  textureSize: (32, 32))
                controller.setInstancedBatch(batchKey: "trees",
                                             assetId: "oak",
                                             instances: [
                                                EndureInstanceInput(id: "oak-1",
                                                                    latitude: 37.8044,
                                                                    longitude: -122.2712,
                                                                    hasWindFlex: true)
                                             ])
                controller.setKitPalette(id: "pal_main", rgba: kitPalRGBA, width: 64, height: 64)
                controller.registerKitModule(key: "kit_house_a",
                                             paletteId: "pal_main",
                                             vertices: kitVerts,
                                             stdIndices: kitStdIndices,
                                             nightIndices: [])
                controller.upsertKitTileInstances(tileKey: "15/5254/12661",
                                                  tileLat: 37.8044,
                                                  tileLng: -122.2712,
                                                  instances: kitInstances,
                                                  ranges: kitRanges)
                controller.setDrapedRoutes([
                    EndureDrapedRoute(id: "route-1", points: [
                        EndureDrapedRoutePoint(latitude: 37.8044, longitude: -122.2712),
                        EndureDrapedRoutePoint(latitude: 37.8054, longitude: -122.2702)
                    ])
                ])
                controller.setOverlayVolumes([
                    EndureOverlayVolume(id: "vol-1",
                                        latitude: 37.8044,
                                        longitude: -122.2712,
                                        kind: .aqiColumn(aqi: 80, heightMeters: 60),
                                        color: SIMD4<Float>(1, 0.5, 0, 0.6))
                ])

                // Render one active Metal frame to upload and commit all GPU buffers & textures.
                let didRender = await renderOneOffscreenFrame(engine: engine,
                                                              texture: renderTarget,
                                                              clock: clock,
                                                              time: Double(cycle))
                XCTAssertTrue(didRender, "Cycle \(cycle): frame must render and allocate GPU resources")

                peakCounters = renderRuntime.diagnostics().gpuCounters
                XCTAssertGreaterThan(peakCounters.gpuMemoryBytes, 0, "Cycle \(cycle): expected non-zero GPU memory")
                XCTAssertGreaterThan(peakCounters.bufferCount, 0, "Cycle \(cycle): expected live Metal buffers")
                XCTAssertGreaterThan(peakCounters.textureCount, 0, "Cycle \(cycle): expected live Metal textures")
                XCTAssertGreaterThan(peakCounters.tileCount, 0, "Cycle \(cycle): expected live tiles")
                XCTAssertEqual(peakCounters.bufferBytes + peakCounters.textureBytes, peakCounters.gpuMemoryBytes)
                XCTAssertEqual(peakCounters.submittedFrameCount, 1)

                if let expected = firstPeakBytes {
                    XCTAssertEqual(peakCounters.gpuMemoryBytes, expected,
                                   "Cycle \(cycle): peak GPU bytes must stay flat (no cumulative growth across cycles)")
                } else {
                    firstPeakBytes = peakCounters.gpuMemoryBytes
                }

                // Tear down controller + runtime + engine.
                controller.clearAllResources()
                endureRuntime.detachController(renderRuntime: renderRuntime)
                engine.prepareForDiscard()

                postTeardownCounters = engine.gpuMemoryCounters()
                XCTAssertEqual(postTeardownCounters.gpuMemoryBytes, 0, "Cycle \(cycle): GPU bytes must return to 0 on teardown")
                XCTAssertEqual(postTeardownCounters.bufferCount, 0, "Cycle \(cycle): live buffer count must return to 0")
                XCTAssertEqual(postTeardownCounters.bufferBytes, 0, "Cycle \(cycle): live buffer bytes must return to 0")
                XCTAssertEqual(postTeardownCounters.textureCount, 0, "Cycle \(cycle): live texture count must return to 0")
                XCTAssertEqual(postTeardownCounters.textureBytes, 0, "Cycle \(cycle): live texture bytes must return to 0")
                XCTAssertEqual(postTeardownCounters.tileCount, 0, "Cycle \(cycle): live tile count must return to 0")

                renderRuntime.detachRenderer()
                renderRuntime.stop()
            }

            // Verify zero retain cycles: both engine and controller deallocated cleanly.
            XCTAssertNil(weakEngine, "Cycle \(cycle): RenderFrameEngine must deallocate without retain cycles")
            XCTAssertNil(weakController, "Cycle \(cycle): ImmersiveMapEndureController must deallocate without retain cycles")

            tableLines.append(String(format: "%5d | %10d | %4d (%10d B) | %4d (%10d B) | %10d | %13d | %12d | %11d | %13d | OK",
                                     cycle,
                                     peakCounters.gpuMemoryBytes,
                                     peakCounters.bufferCount, peakCounters.bufferBytes,
                                     peakCounters.textureCount, peakCounters.textureBytes,
                                     peakCounters.tileCount,
                                     postTeardownCounters.gpuMemoryBytes,
                                     postTeardownCounters.bufferCount,
                                     postTeardownCounters.textureCount,
                                     postTeardownCounters.tileCount))
        }

        print(tableLines.joined(separator: "\n"))
    }

    // MARK: - Helpers

    @MainActor
    private func renderOneOffscreenFrame(engine: RenderFrameEngine,
                                         texture: MTLTexture,
                                         clock: RenderFrameScriptedClock,
                                         time: TimeInterval) async -> Bool {
        clock.setTime(time)
        return await withCheckedContinuation { continuation in
            let request = RenderFrameOffscreenRequest(texture: texture,
                                                      drawSize: CGSize(width: texture.width, height: texture.height),
                                                      pixelsPerPoint: 1) { success in
                continuation.resume(returning: success)
            }
            if engine.render(offscreen: request) == false {
                continuation.resume(returning: false)
            }
        }
    }
}
