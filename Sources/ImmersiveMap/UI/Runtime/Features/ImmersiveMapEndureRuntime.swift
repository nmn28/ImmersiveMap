// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation

/// View-level runtime bridging an attached `ImmersiveMapEndureController` to the
/// engine's render graph (`EndureRenderSource`), render loop (continuous rendering
/// & `onBeforeFrame`), terrain relief store, scene model selection, and live
/// `SceneSettings` environment synchronization.
final class ImmersiveMapEndureRuntime: EndureRenderSource, @unchecked Sendable {
    private let lock = NSLock()
    private var attachedController: ImmersiveMapEndureController?
    private weak var renderRuntimeRef: ImmersiveMapRenderRuntime?
    private weak var reliefStore: GroundReliefStore?
    private var activeEnvironmentOverride: EndureEnvironmentSettings?
    private var environmentSettingsChangedHandler: (@MainActor (EndureEnvironmentSettings) -> Void)?
    private var controllerDetachedHandler: (@MainActor () -> Void)?

    init() {}

    @MainActor
    var onEnvironmentSettingsChanged: (@MainActor (EndureEnvironmentSettings) -> Void)? {
        get { lock.withLock { environmentSettingsChangedHandler } }
        set { lock.withLock { environmentSettingsChangedHandler = newValue } }
    }

    @MainActor
    var onControllerDetached: (@MainActor () -> Void)? {
        get { lock.withLock { controllerDetachedHandler } }
        set { lock.withLock { controllerDetachedHandler = newValue } }
    }

    @MainActor
    func isAttachedController(_ controller: ImmersiveMapEndureController?) -> Bool {
        lock.withLock { attachedController === controller }
    }

    @MainActor
    func attachController(_ newController: ImmersiveMapEndureController?,
                          renderRuntime: ImmersiveMapRenderRuntime,
                          viewportRuntime: ImmersiveMapViewportRuntime,
                          sceneModelSelection: SceneModelSelection) {
        let previous = lock.withLock { () -> ImmersiveMapEndureController? in
            let prev = attachedController
            attachedController = newController
            renderRuntimeRef = newController != nil ? renderRuntime : nil
            if newController == nil {
                activeEnvironmentOverride = nil
            }
            return prev
        }
        guard previous !== newController else { return }
        previous?.detachRuntime(ownedBy: self)

        guard let newController else {
            renderRuntime.setEndureContinuousRenderingActive(false)
            renderRuntime.setEndureAmbientEffectsRenderingActive(false)
            renderRuntime.setBeforeFrameAction(nil)
            onControllerDetached?()
            return
        }

        newController.attachRuntime(
            owner: self,
            onStateChanged: { [weak renderRuntime] in
                renderRuntime?.requestFrame(reason: .externalStateChanged)
            },
            onEnvironmentChanged: { [weak self] env in
                guard let self else { return }
                self.lock.withLock {
                    self.activeEnvironmentOverride = env.synchronizeSceneSettings ? env : nil
                }
                self.onEnvironmentSettingsChanged?(env)
            },
            onRenderPacingChanged: { [weak renderRuntime] demand in
                renderRuntime?.setEndureContinuousRenderingActive(demand.wantsFullRateContinuous)
                renderRuntime?.setEndureAmbientEffectsRenderingActive(demand.wantsAmbientEffects)
            },
            onBeforeFrameChanged: { [weak renderRuntime] action in
                renderRuntime?.setBeforeFrameAction(action)
            },
            elevationSampler: { [weak self] lng, lat in
                guard let self else { return nil }
                let store = self.lock.withLock { self.reliefStore }
                return store?.elevationMetres(longitude: lng, latitude: lat)
            },
            sceneModelHitTester: { [weak sceneModelSelection, weak viewportRuntime] point, viewportSize in
                guard let sceneModelSelection, let viewportRuntime else { return nil }
                let scale = viewportRuntime.contentsScale
                guard let hit = sceneModelSelection.hitTest(at: point, contentsScale: scale),
                      let coord = hit.coordinate else {
                    return nil
                }
                return (id: hit.selection.objectID, coordinate: coord)
            },
            renderDiagnosticsProvider: { [weak renderRuntime] in
                renderRuntime?.diagnostics()
            }
        )
        renderRuntime.requestFrame(reason: .externalStateChanged)
    }

    @MainActor
    func detachController(renderRuntime: ImmersiveMapRenderRuntime? = nil) {
        let prev = lock.withLock { () -> ImmersiveMapEndureController? in
            let p = attachedController
            attachedController = nil
            renderRuntimeRef = nil
            activeEnvironmentOverride = nil
            return p
        }
        prev?.detachRuntime(ownedBy: self)
        renderRuntime?.setEndureContinuousRenderingActive(false)
        renderRuntime?.setEndureAmbientEffectsRenderingActive(false)
        renderRuntime?.setBeforeFrameAction(nil)
        onControllerDetached?()
    }

    func attachReliefStore(_ store: GroundReliefStore?) {
        lock.withLock {
            reliefStore = store
        }
    }

    /// Applies any active Endure environment override (`sunDirection`, fog/haze,
    /// sky/horizon, stars) on top of base `ImmersiveMapSettings`.
    func applyingEnvironmentOverride(to settings: ImmersiveMapSettings) -> ImmersiveMapSettings {
        guard let env = lock.withLock({ activeEnvironmentOverride }) else {
            return settings
        }
        return env.applying(to: settings)
    }

    // MARK: - EndureRenderSource (Render Thread Safe)

    func currentEndureSnapshot() -> EndureWorldSnapshot? {
        let controller = lock.withLock { attachedController }
        return controller?.snapshot()
    }

    func currentNightFactor() -> Float {
        let controller = lock.withLock { attachedController }
        return controller?.currentNightFactor() ?? 0
    }

    func reportGpuMemoryBytes(_ bytes: Int) {
        let controller = lock.withLock { attachedController }
        controller?.updateGpuMemoryBytes(bytes)
    }

    func reportGpuStats(_ stats: EndureGpuStats) {
        let controller = lock.withLock { attachedController }
        controller?.updateGpuStats(stats)
    }

    func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) {
        let controller = lock.withLock { attachedController }
        controller?.evictKitModules(evicted)
    }

    func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)]) {
        let controller = lock.withLock { attachedController }
        controller?.markKitModulesGpuResident(uploaded)
    }

    func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {
        let controller = lock.withLock { attachedController }
        controller?.updateModelArchiveReplacedOsmIds(ids)
    }

    func recordPickFrameState(_ state: EndurePickFrameState) {
        let controller = lock.withLock { attachedController }
        controller?.updatePickFrameState(state)
    }

    func requestOverlayFrame() {
        Task { @MainActor [weak self] in
            guard let self else { return }
            let runtime = self.lock.withLock { self.renderRuntimeRef }
            runtime?.requestFrame(reason: .externalStateChanged)
        }
    }
}
