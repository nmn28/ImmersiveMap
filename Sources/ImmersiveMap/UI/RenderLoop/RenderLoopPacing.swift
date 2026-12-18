// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Foundation
import QuartzCore

/// 3-tier on-demand render-loop pacing tier.
public enum RenderLoopTier: String, Equatable, Sendable {
    /// Full rate (60/120 fps): active user gestures, camera movement/animation,
    /// active avatar/explicit continuous animation, or tiles loading/fading in.
    case fullRate = "fullRate"
    /// Low-rate ambient effects (20 fps): camera/gestures/tiles are idle while
    /// ambient animated effects (water tiles, `cloudCover > 0.01`, wind batches)
    /// are active within the 10-second idle pause window.
    case idleAmbient = "idleAmbient"
    /// Paused (0 fps, `isPaused = true`): 10+ seconds idle, app inactive/backgrounded,
    /// view parked, or no pending work.
    case paused = "paused"
}

/// Snapshot of the render loop's current 3-tier pacing policy and lifecycle state.
public struct RenderLoopPolicyState: Equatable, Sendable {
    public let tier: RenderLoopTier
    public let preferredFramesPerSecond: Int
    public let isPaused: Bool
    public let isAppActive: Bool
    public let isParked: Bool
    public let hasAmbientEffects: Bool
    public let isAmbientIdlePaused: Bool
    public let idleElapsedSeconds: Double
    public let idlePauseTimeoutSeconds: Double
    public let allowsFrameRateHeadroom: Bool
    public let activeReasons: [String]

    public init(tier: RenderLoopTier,
                preferredFramesPerSecond: Int,
                isPaused: Bool,
                isAppActive: Bool,
                isParked: Bool,
                hasAmbientEffects: Bool,
                isAmbientIdlePaused: Bool,
                idleElapsedSeconds: Double,
                idlePauseTimeoutSeconds: Double,
                allowsFrameRateHeadroom: Bool,
                activeReasons: [String]) {
        self.tier = tier
        self.preferredFramesPerSecond = preferredFramesPerSecond
        self.isPaused = isPaused
        self.isAppActive = isAppActive
        self.isParked = isParked
        self.hasAmbientEffects = hasAmbientEffects
        self.isAmbientIdlePaused = isAmbientIdlePaused
        self.idleElapsedSeconds = idleElapsedSeconds
        self.idlePauseTimeoutSeconds = idlePauseTimeoutSeconds
        self.allowsFrameRateHeadroom = allowsFrameRateHeadroom
        self.activeReasons = activeReasons
    }
}

/// Keeps the reasons why the render loop must keep running.
/// Picks the frame rate and pause state for the `CAMetalDisplayLink` based on render loop activity.
final class RenderLoopPacing {
    enum Activity: String, CaseIterable {
        case interaction = "interaction"
        case labelFade = "label fade"
        case cameraAnimation = "camera animation"
        case pinAnimation = "pin animation"
        case sceneModelAnimation = "scene model animation"
        /// The buildings or the models rising out of the ground.
        case extrusionRise = "extrusion rise"
        /// The animated zoom settling on the camera's (`AnimatedZoom`).
        case animatedZoom = "animated zoom"
        /// A camera position set from outside through
        /// `ImmersiveMapCameraController.jump`: an app driving the camera
        /// once per frame (its own animation, a follow camera fed by a
        /// location stream). Held for a short grace period after every jump
        /// so a series of jumps keeps the display link running the way a gesture
        /// does, instead of pausing it after each one-shot frame and
        /// resuming it on the next jump, which loses vsyncs.
        case externalCameraDrive = "external camera drive"
        /// Full-rate ProMotion-paced rendering explicitly requested by the Endure
        /// controller (active avatar animation or replay playback).
        case endureContinuous = "endure continuous"
        /// Ambient animated Endure effects (water tiles, `cloudCover > 0.01`,
        /// weather, or wind-flexed instanced batches). Ticks at 20 fps while
        /// camera/gestures/tiles are idle, then pauses to 0 fps after 10 s idle.
        case endureAmbientEffects = "endure ambient effects"

        var usesInteractionFrameRate: Bool {
            switch self {
            case .interaction,
                 .cameraAnimation,
                 .pinAnimation,
                 .sceneModelAnimation,
                 .extrusionRise,
                 .animatedZoom,
                 .externalCameraDrive,
                 .endureContinuous:
                return true
            case .labelFade,
                 .endureAmbientEffects:
                return false
            }
        }
    }

    /// Ceilings imposed by the device's power situation, applied on top of the
    /// configured rates regardless of which activities are running.
    struct PowerConstraintState: Equatable {
        /// Hard frame-rate ceiling; nil leaves the configured rates untouched.
        var maximumFramesPerSecond: Int?
        /// Whether interaction-class activities may still ride above the
        /// configured floor to ProMotion rates.
        var allowsProMotionHeadroom: Bool

        static let unconstrained = PowerConstraintState(maximumFramesPerSecond: nil,
                                                    allowsProMotionHeadroom: true)

        /// Serious thermal pressure caps rendering at 60, critical at 30, and
        /// both revoke ProMotion headroom. Low Power Mode only revokes the
        /// headroom: the configured floor stays, so interactions remain smooth
        /// while the display stops being driven above what was asked for.
        static func resolve(thermalState: ProcessInfo.ThermalState,
                            isLowPowerModeEnabled: Bool) -> PowerConstraintState {
            var constraints = PowerConstraintState.unconstrained
            switch thermalState {
            case .serious:
                constraints.maximumFramesPerSecond = 60
            case .critical:
                constraints.maximumFramesPerSecond = 30
            case .nominal, .fair:
                break
            @unknown default:
                break
            }
            if isLowPowerModeEnabled || constraints.maximumFramesPerSecond != nil {
                constraints.allowsProMotionHeadroom = false
            }
            return constraints
        }
    }

    /// How long the loop stays awake after a camera position set from
    /// outside. Long enough that a driver at 30 Hz with jitter never lets the
    /// link pause between two sets; short enough that a lone jump costs about
    /// a dozen identical frames at 120 Hz before the link sleeps again.
    static let externalCameraDriveGraceSeconds: CFTimeInterval = 0.1
    /// Frame rate for idle ambient animated effects (water, clouds, wind).
    static let ambientEffectsFramesPerSecond: Int = 20
    /// Seconds of idle (no user input, camera change, tile arrival, or explicit
    /// render request) before ambient animated effects pause completely (0 fps).
    static let idlePauseTimeoutSeconds: CFTimeInterval = 10.0

    private var configuration: ImmersiveMapSettings.RenderLoopSettings
    private var powerConstraints: PowerConstraintState = .unconstrained
    private var requestedFrameReason: RenderInvalidationReason?
    private var activeRenderingActivities: Set<Activity> = []
    private var externalCameraDriveDeadline: CFTimeInterval?
    /// Timestamp of the last user interaction, camera change, tile arrival, or
    /// explicit render request; used to auto-pause ambient effects after 10 s idle.
    private var lastActivityTimestamp: CFTimeInterval?
    /// True once ambient-only rendering has been idle for `idlePauseTimeoutSeconds`.
    private(set) var isAmbientIdlePaused = false
    /// False while the app/scene is `.inactive` or `.background`; immediately
    /// pauses the display link and blocks all Metal frame submissions.
    private(set) var isAppActive = true
    // A view parked in the reuse pool has nothing to present into: rendering
    // is fully gated off regardless of pending requests or activities, which
    // pauses the display link. Requests and activities keep accumulating and
    // take effect again on adoption.
    private var isParked = false

    init(configuration: ImmersiveMapSettings.RenderLoopSettings) {
        self.configuration = configuration
    }

    func applyConfiguration(_ configuration: ImmersiveMapSettings.RenderLoopSettings) {
        self.configuration = configuration
    }

    func applyPowerConstraintState(_ constraints: PowerConstraintState) {
        powerConstraints = constraints
    }

    private var hasActiveNonAmbientActivity: Bool {
        activeRenderingActivities.contains { $0 != .endureAmbientEffects }
    }

    var needsFrameRendering: Bool {
        guard isParked == false, isAppActive else {
            return false
        }
        if configuration.forceContinuousRendering || requestedFrameReason != nil {
            return true
        }
        if hasActiveNonAmbientActivity {
            return true
        }
        if activeRenderingActivities.contains(.endureAmbientEffects) {
            return isAmbientIdlePaused == false
        }
        return false
    }

    func setParked(_ parked: Bool, at now: CFTimeInterval = CACurrentMediaTime()) {
        let wasParked = isParked
        isParked = parked
        if wasParked && parked == false {
            noteActivity(at: now)
        }
    }

    func setAppActive(_ active: Bool, at now: CFTimeInterval = CACurrentMediaTime()) {
        let wasActive = isAppActive
        isAppActive = active
        if active && wasActive == false {
            noteActivity(at: now)
        }
    }

    func pauseRenderingForInactive() {
        isAppActive = false
    }

    var isCameraAnimationRenderingActive: Bool {
        activeRenderingActivities.contains(.cameraAnimation)
    }

    var shouldPauseDisplayLink: Bool {
        needsFrameRendering == false
    }

    var currentTier: RenderLoopTier {
        guard isParked == false, isAppActive else {
            return .paused
        }
        if configuration.forceContinuousRendering
            || activeRenderingActivities.contains(where: \.usesInteractionFrameRate)
            || activeRenderingActivities.contains(.labelFade)
            || requestedFrameReason != nil {
            return .fullRate
        }
        if activeRenderingActivities.contains(.endureAmbientEffects), isAmbientIdlePaused == false {
            return .idleAmbient
        }
        return .paused
    }

    var targetFramesPerSecond: Int {
        guard isParked == false, isAppActive else {
            return 0
        }
        if configuration.forceContinuousRendering {
            return powerConstrained(configuration.interactionFramesPerSecond)
        }
        if activeRenderingActivities.contains(where: \.usesInteractionFrameRate) {
            return powerConstrained(configuration.interactionFramesPerSecond)
        }
        if activeRenderingActivities.contains(.labelFade) {
            return powerConstrained(configuration.labelFadeFramesPerSecond)
        }
        if activeRenderingActivities.contains(.endureAmbientEffects), isAmbientIdlePaused == false {
            return powerConstrained(Self.ambientEffectsFramesPerSecond)
        }
        return 0
    }

    /// True when the current target rate comes from an interaction-class
    /// activity (or forced continuous rendering): the configured rate is a
    /// floor there and the display link may ride up to the display's maximum
    /// on ProMotion hardware. The label fade and ambient effects keep their
    /// deliberately low cadence and get no headroom, and power constraints
    /// (thermal pressure, Low Power Mode) revoke it globally.
    var allowsFrameRateHeadroom: Bool {
        guard isParked == false, isAppActive, powerConstraints.allowsProMotionHeadroom else {
            return false
        }
        return configuration.forceContinuousRendering
            || activeRenderingActivities.contains(where: \.usesInteractionFrameRate)
    }

    private func powerConstrained(_ framesPerSecond: Int) -> Int {
        guard let ceiling = powerConstraints.maximumFramesPerSecond else {
            return framesPerSecond
        }
        return min(framesPerSecond, ceiling)
    }

    func requestOneFrame(reason: RenderInvalidationReason,
                         at now: CFTimeInterval = CACurrentMediaTime()) {
        requestedFrameReason = reason
        noteActivity(at: now)
    }

    func setRenderingActivity(_ activity: Activity,
                              isActive: Bool,
                              at now: CFTimeInterval = CACurrentMediaTime()) {
        let wasActive = activeRenderingActivities.contains(activity)
        if isActive {
            activeRenderingActivities.insert(activity)
        } else {
            activeRenderingActivities.remove(activity)
        }

        guard isActive != wasActive else {
            return
        }

        if activity == .endureAmbientEffects {
            if isActive {
                // Anchor the 10-second idle countdown when ambient effects first appear.
                if lastActivityTimestamp == nil {
                    lastActivityTimestamp = now
                }
                isAmbientIdlePaused = false
            } else {
                isAmbientIdlePaused = false
            }
        } else {
            // Starting or finishing a full-rate/fade activity resets the 10-second
            // idle window so ambient effects run for 10 s after activity settles.
            noteActivity(at: now)
        }
    }

    func consumeOneFrameRequest() {
        requestedFrameReason = nil
    }

    /// A camera position was set from outside at `now`: holds the
    /// `.externalCameraDrive` activity for the grace period from `now`.
    /// Every further set restarts the period.
    func noteExternalCameraDrive(at now: CFTimeInterval) {
        externalCameraDriveDeadline = now + Self.externalCameraDriveGraceSeconds
        activeRenderingActivities.insert(.externalCameraDrive)
        noteActivity(at: now)
    }

    /// Called once per display-link tick: drops the external camera drive
    /// activity once its grace period has passed, so the link can pause again.
    func expireExternalCameraDrive(at now: CFTimeInterval) {
        guard let deadline = externalCameraDriveDeadline, now >= deadline else {
            return
        }
        externalCameraDriveDeadline = nil
        activeRenderingActivities.remove(.externalCameraDrive)
        // Start the 10-second ambient idle countdown from when camera motion settled.
        lastActivityTimestamp = deadline
    }

    /// Advances time-dependent pacing timers (external camera drive grace and
    /// the 10-second idle auto-pause for ambient animated effects).
    func advance(at now: CFTimeInterval) {
        expireExternalCameraDrive(at: now)

        if configuration.forceContinuousRendering
            || requestedFrameReason != nil
            || hasActiveNonAmbientActivity {
            lastActivityTimestamp = now
            isAmbientIdlePaused = false
            return
        }

        guard activeRenderingActivities.contains(.endureAmbientEffects) else {
            isAmbientIdlePaused = false
            return
        }

        let anchor = lastActivityTimestamp ?? now
        if lastActivityTimestamp == nil {
            lastActivityTimestamp = anchor
        }
        if now - anchor >= Self.idlePauseTimeoutSeconds {
            isAmbientIdlePaused = true
        }
    }

    /// Explicitly wakes the render loop from ambient idle pause and resets the
    /// 10-second idle timer (user input, camera change, tile arrival, `.active`).
    func noteActivity(at now: CFTimeInterval) {
        lastActivityTimestamp = now
        isAmbientIdlePaused = false
    }

    func policyState(at now: CFTimeInterval = CACurrentMediaTime()) -> RenderLoopPolicyState {
        let elapsed: Double
        if let anchor = lastActivityTimestamp {
            elapsed = max(0, now - anchor)
        } else {
            elapsed = 0
        }
        let reasons = activeReasonList
        return RenderLoopPolicyState(
            tier: currentTier,
            preferredFramesPerSecond: targetFramesPerSecond,
            isPaused: shouldPauseDisplayLink,
            isAppActive: isAppActive,
            isParked: isParked,
            hasAmbientEffects: activeRenderingActivities.contains(.endureAmbientEffects),
            isAmbientIdlePaused: isAmbientIdlePaused,
            idleElapsedSeconds: elapsed,
            idlePauseTimeoutSeconds: Self.idlePauseTimeoutSeconds,
            allowsFrameRateHeadroom: allowsFrameRateHeadroom,
            activeReasons: reasons
        )
    }

    private var activeReasonList: [String] {
        var reasons: [String] = []
        if isAppActive == false {
            reasons.append("app inactive")
            return reasons
        }
        if isParked {
            reasons.append("view parked")
            return reasons
        }
        if configuration.forceContinuousRendering {
            reasons.append("force continuous rendering")
        }
        if let requestedFrameReason {
            reasons.append("pending frame: \(requestedFrameReason.description)")
        }
        for activity in Activity.allCases where activeRenderingActivities.contains(activity) {
            if activity == .endureAmbientEffects && isAmbientIdlePaused {
                continue
            }
            reasons.append(activity.rawValue)
        }
        return reasons
    }

    var renderingReasonDescription: String? {
        let reasons = activeReasonList
        return reasons.isEmpty ? nil : reasons.joined(separator: ", ")
    }
}

private extension RenderInvalidationReason {
    var description: String {
        switch self {
        case .tileAvailable:
            return "tile available"
        case .tileRetryDue:
            return "tile retry due"
        case .sceneModelAssetLoaded:
            return "scene model asset loaded"
        case .buildingTileLoaded:
            return "building tile loaded"
        case .layerDataLoaded:
            return "layer data loaded"
        case .externalStateChanged:
            return "external state changed"
        }
    }
}
