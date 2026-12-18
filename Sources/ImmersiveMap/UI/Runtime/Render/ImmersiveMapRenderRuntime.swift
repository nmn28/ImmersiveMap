// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import QuartzCore

/// Live GPU resource & submission counters for a map view's renderer.
public struct ImmersiveMapGPUMemoryCounters: Equatable, Sendable {
    public let gpuMemoryBytes: Int
    public let bufferCount: Int
    public let bufferBytes: Int
    public let textureCount: Int
    public let textureBytes: Int
    public let tileCount: Int
    public let submittedFrameCount: UInt64

    public init(gpuMemoryBytes: Int = 0,
                bufferCount: Int = 0,
                bufferBytes: Int = 0,
                textureCount: Int = 0,
                textureBytes: Int = 0,
                tileCount: Int = 0,
                submittedFrameCount: UInt64 = 0) {
        self.gpuMemoryBytes = gpuMemoryBytes
        self.bufferCount = bufferCount
        self.bufferBytes = bufferBytes
        self.textureCount = textureCount
        self.textureBytes = textureBytes
        self.tileCount = tileCount
        self.submittedFrameCount = submittedFrameCount
    }

    public static let zero = ImmersiveMapGPUMemoryCounters()
}

/// Combined render-loop 3-tier pacing state and live GPU buffer/texture/frame counters.
public struct ImmersiveMapRenderDiagnostics: Equatable, Sendable {
    public let renderLoopPolicy: RenderLoopPolicyState
    public let gpuCounters: ImmersiveMapGPUMemoryCounters

    public init(renderLoopPolicy: RenderLoopPolicyState,
                gpuCounters: ImmersiveMapGPUMemoryCounters) {
        self.renderLoopPolicy = renderLoopPolicy
        self.gpuCounters = gpuCounters
    }
}

/// Owns the render-loop runtime state of a single map view.
/// Wraps `ImmersiveMapRenderDriver`, tracks render activities, frame requests, and renderer attachment.
package final class ImmersiveMapRenderRuntime {
    private let driver: ImmersiveMapRenderDriver
    /// The engine the driver renders with, kept here for the frame index the
    /// rendered-frame event reports; the driver owns the attachment.
    private weak var renderer: RenderFrameEngine?
    /// The app's `onFrameRendered` action, if any. Called on the main thread
    /// from the display-link callback, after the frame committed.
    private var frameRenderedAction: ((ImmersiveMapRenderedFrame) -> Void)?
    /// The Endure controller's `onBeforeFrame` callback invoked on the main thread
    /// inside the ProMotion display-link tick right before rendering.
    private var beforeFrameAction: ((Double) -> Void)?
    /// The app's `onTerrainSurroundingsChange` action, if any, called on the
    /// main thread after a frame whose reading differs from the last one
    /// delivered, and after the first frame.
    private var terrainSurroundingsAction: ((ImmersiveMapTerrainSurroundings?) -> Void)?
    private var deliveredTerrainSurroundings: ImmersiveMapTerrainSurroundings?
    private var hasDeliveredTerrainSurroundings = false

    init(configuration: ImmersiveMapSettings.RenderLoopSettings) {
        self.driver = ImmersiveMapRenderDriver(configuration: configuration)
    }

    /// The projection of the last frame the engine drew, nil before the
    /// first one.
    var currentScreenProjection: GeoScreenProjectionMath.FrameConstants? {
        renderer?.currentScreenProjection
    }

    func surfaceLiftWorldUnits(at coordinate: GeoCoordinate,
                               constants: GeoScreenProjectionMath.FrameConstants) -> Float {
        renderer?.surfaceLiftWorldUnits(at: coordinate, constants: constants) ?? 0
    }

    var cameraAnimationRenderingActive: Bool {
        driver.cameraAnimationRenderingActive
    }

    var isAppActive: Bool {
        driver.isAppActive
    }

    var isPaused: Bool {
        driver.isPaused
    }

    var preferredFramesPerSecond: Int {
        driver.preferredFramesPerSecond
    }

    func policyState(at now: CFTimeInterval = CACurrentMediaTime()) -> RenderLoopPolicyState {
        driver.policyState(at: now)
    }

    func diagnostics(at now: CFTimeInterval = CACurrentMediaTime()) -> ImmersiveMapRenderDiagnostics {
        let policy = driver.policyState(at: now)
        let counters = renderer?.gpuMemoryCounters() ?? .zero
        return ImmersiveMapRenderDiagnostics(renderLoopPolicy: policy, gpuCounters: counters)
    }

    @MainActor
    func start(frameDelegate: ImmersiveMapRenderDriverFrameDelegate,
               layer: CAMetalLayer) {
        driver.start(frameDelegate: frameDelegate,
                     layer: layer)
    }

    func stop() {
        driver.stop()
    }

    func setParked(_ parked: Bool) {
        driver.setParked(parked)
    }

    func setAppActive(_ active: Bool) {
        driver.setAppActive(active)
        renderer?.setAppActive(active)
    }

    func pauseRenderingForInactive() {
        setAppActive(false)
    }

    func attachRenderer(_ renderer: RenderFrameEngine) {
        self.renderer = renderer
        driver.attachRenderer(renderer)
    }

    func detachRenderer() {
        renderer = nil
        driver.detachRenderer()
    }

    func setFrameRenderedAction(_ action: ((ImmersiveMapRenderedFrame) -> Void)?) {
        frameRenderedAction = action
    }

    func setBeforeFrameAction(_ action: ((Double) -> Void)?) {
        beforeFrameAction = action
    }

    @MainActor
    func invokeBeforeFrame(timestamp: Double) {
        beforeFrameAction?(timestamp)
    }

    /// An action set where there was none hears the current reading with
    /// the next frame. SwiftUI hands the same action again on every update
    /// of the hierarchy, which changes nothing here.
    func setTerrainSurroundingsAction(_ action: ((ImmersiveMapTerrainSurroundings?) -> Void)?) {
        if terrainSurroundingsAction == nil, action != nil {
            hasDeliveredTerrainSurroundings = false
        }
        terrainSurroundingsAction = action
    }

    func updateRenderLoopSettings(_ settings: ImmersiveMapSettings.RenderLoopSettings) {
        driver.updateRenderLoopSettings(settings)
    }

    func applyPowerConstraintState(_ constraints: RenderLoopPacing.PowerConstraintState) {
        driver.applyPowerConstraintState(constraints)
    }

    package func requestFrame(reason: RenderInvalidationReason = .externalStateChanged) {
        driver.requestFrame(reason: reason)
    }

    func setLabelFadeRenderingActive(_ isActive: Bool) {
        driver.setActivity(.labelFade,
                           active: isActive)
    }

    func setCameraAnimationRenderingActive(_ isActive: Bool) {
        driver.setActivity(.cameraAnimation,
                           active: isActive)
    }

    func setPinAnimationRenderingActive(_ isActive: Bool) {
        driver.setActivity(.pinAnimation,
                           active: isActive)
    }

    func setSceneModelAnimationRenderingActive(_ isActive: Bool) {
        driver.setActivity(.sceneModelAnimation,
                           active: isActive)
    }

    func setExtrusionRiseRenderingActive(_ isActive: Bool) {
        driver.setActivity(.extrusionRise,
                           active: isActive)
    }

    func setAnimatedZoomRenderingActive(_ isActive: Bool) {
        driver.setActivity(.animatedZoom,
                           active: isActive)
    }

    func setInteractionRenderingActive(_ isActive: Bool) {
        driver.setActivity(.interaction,
                           active: isActive)
    }

    func setEndureContinuousRenderingActive(_ isActive: Bool) {
        driver.setActivity(.endureContinuous,
                           active: isActive)
    }

    func setEndureAmbientEffectsRenderingActive(_ isActive: Bool) {
        driver.setActivity(.endureAmbientEffects,
                           active: isActive)
    }

    /// See `ImmersiveMapRenderDriver.noteExternalCameraDrive`.
    func noteExternalCameraDrive() {
        driver.noteExternalCameraDrive()
    }

    func applyRenderActivityState(_ state: RenderActivityState) {
        setLabelFadeRenderingActive(state.labelFadeRenderingActive)
        setPinAnimationRenderingActive(state.pinAnimationRenderingActive)
        setSceneModelAnimationRenderingActive(state.sceneModelAnimationRenderingActive)
        setExtrusionRiseRenderingActive(state.extrusionRiseRenderingActive)
        setAnimatedZoomRenderingActive(state.animatedZoomRenderingActive)
    }

    func beginFrame(at now: CFTimeInterval = CACurrentMediaTime()) -> Bool {
        driver.beginFrame(at: now)
    }

    func continueFrameAfterPreparation() -> Bool {
        driver.continueFrameAfterPreparation()
    }

    /// Renders one display-link update. `frameStartTime` is when the update
    /// arrived and `targetPresentationTimestamp` when the display is expected
    /// to show it; a frame that schedules is reported to the app's
    /// `onFrameRendered` action with both, a skipped update reports nothing.
    @discardableResult
    func renderFrame(layer: CAMetalLayer,
                     drawable: any CAMetalDrawable,
                     frameStartTime: CFTimeInterval,
                     targetPresentationTimestamp: CFTimeInterval,
                     viewportRuntime: ImmersiveMapViewportRuntime) -> Bool {
        let didSchedule = driver.renderFrame(layer: layer,
                                             drawable: drawable,
                                             isRenderable: viewportRuntime.isRenderable)
        reportTerrainSurroundings()
        guard didSchedule, let frameRenderedAction else {
            return didSchedule
        }
        let diagnostics = renderer?.currentDiagnostics
        let frame = ImmersiveMapRenderedFrame(
            frameIndex: diagnostics?.frameIndex ?? 0,
            cpuDuration: max(0, CACurrentMediaTime() - frameStartTime),
            targetPresentationTimestamp: targetPresentationTimestamp,
            visibleTileCount: diagnostics?.counterValue(.visibleTiles) ?? 0,
            pendingTileCount: diagnostics?.counterValue(.requestedTiles) ?? 0,
            pendingTerrainTileCount: diagnostics?.counterValue(.pendingTerrainTiles) ?? 0,
            pendingSceneModelMeshCount: diagnostics?.counterValue(.pendingSceneModelMeshes) ?? 0,
            modelTileCount: diagnostics?.counterValue(.modelTiles) ?? 0,
            pendingModelTileCount: diagnostics?.counterValue(.pendingModelTiles) ?? 0,
            buildingTileCount: diagnostics?.counterValue(.buildingTiles) ?? 0,
            pendingBuildingTileCount: diagnostics?.counterValue(.pendingBuildingTiles) ?? 0,
            pendingLayerMeshCount: diagnostics?.counterValue(.pendingLayerMeshes) ?? 0)
        frameRenderedAction(frame)
        return didSchedule
    }

    /// The engine's reading of the country around the camera
    /// (`RenderFrameEngine.currentTerrainSurroundings`), handed to the app
    /// when it differs from the last one it heard. Whether or not the frame
    /// reached a drawable: the reading is the frame's input, not its output.
    private func reportTerrainSurroundings() {
        guard let terrainSurroundingsAction, let renderer else {
            return
        }
        let surroundings = renderer.currentTerrainSurroundings
        guard hasDeliveredTerrainSurroundings == false || surroundings != deliveredTerrainSurroundings else {
            return
        }
        deliveredTerrainSurroundings = surroundings
        hasDeliveredTerrainSurroundings = true
        terrainSurroundingsAction(surroundings)
    }
}
