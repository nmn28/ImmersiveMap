// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Foundation

/// Public thread-safe handle to query the attached map's live terrain relief
/// elevations and react whenever new relief tiles finish loading.
///
/// Attach via `ImmersiveMapView.terrainController(_:)`.
/// Thread-safe (`@unchecked Sendable`): elevation queries can be called from
/// any thread and sample the exact same `GroundReliefStore` / `GroundReliefTile`
/// bilinear heights the renderer uses.
public final class ImmersiveMapTerrainController: @unchecked Sendable {
    private let lock = NSLock()
    private weak var store: GroundReliefStore?
    private weak var storeOwner: AnyObject?
    private var reliefLoadedHandler: (() -> Void)?

    public init() {}

    /// Invoked on the main thread whenever the attached map's `GroundReliefStore`
    /// finishes loading a relief tile, so callers can re-sample terrain elevation
    /// or re-place anchored content immediately.
    public var onReliefLoaded: (() -> Void)? {
        get {
            lock.lock()
            defer { lock.unlock() }
            return reliefLoadedHandler
        }
        set {
            lock.lock()
            reliefLoadedHandler = newValue
            lock.unlock()
        }
    }

    /// Samples the terrain elevation in metres at `(longitude, latitude)` (degrees)
    /// from the finest resident relief tile covering that point, using the same
    /// bilinear height interpolation the engine renders with.
    ///
    /// Returns `nil` if no relief store is attached (e.g. ground relief is disabled
    /// or the renderer has not been created yet) or if no relief tile covering
    /// `(longitude, latitude)` has finished loading yet.
    public func elevation(longitude: Double, latitude: Double) -> Double? {
        lock.lock()
        let currentStore = store
        lock.unlock()
        guard let currentStore else {
            return nil
        }
        return currentStore.elevationMetres(longitude: longitude, latitude: latitude)
    }

    /// Convenience overload sampling elevation in metres at `coordinate`.
    public func elevation(at coordinate: GeoCoordinate) -> Double? {
        elevation(longitude: coordinate.longitude, latitude: coordinate.latitude)
    }

    func attachStore(_ newStore: GroundReliefStore?, owner: AnyObject) {
        lock.lock()
        store = newStore
        storeOwner = owner
        lock.unlock()
    }

    /// Clears the store binding only if `owner` still owns it, preventing a
    /// dismantled view from detaching a controller already rebound to a newer view.
    func clearStore(ownedBy owner: AnyObject) {
        lock.lock()
        if storeOwner === owner {
            store = nil
            storeOwner = nil
        }
        lock.unlock()
    }

    /// Delivers `onReliefLoaded` on the main thread.
    @MainActor
    func notifyReliefLoaded() {
        lock.lock()
        let handler = reliefLoadedHandler
        lock.unlock()
        handler?()
    }
}

/// Alias for ``ImmersiveMapTerrainController``.
public typealias ImmersiveMapTerrainProbe = ImmersiveMapTerrainController
