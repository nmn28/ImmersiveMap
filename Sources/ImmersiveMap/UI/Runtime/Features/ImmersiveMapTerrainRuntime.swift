// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Foundation

/// Owns the terrain controller and `.onReliefLoaded` callback attached to a
/// single map view runtime, bridging the active renderer's `GroundReliefStore`
/// to public elevation queries and relief-loaded notifications.
@MainActor
final class ImmersiveMapTerrainRuntime {
    private weak var controller: ImmersiveMapTerrainController?
    private weak var currentStore: GroundReliefStore?
    var onReliefLoadedAction: (() -> Void)?

    func attachController(_ newController: ImmersiveMapTerrainController?) {
        guard controller !== newController else {
            return
        }
        controller?.clearStore(ownedBy: self)
        controller = newController
        newController?.attachStore(currentStore, owner: self)
    }

    func detachController() {
        controller?.clearStore(ownedBy: self)
        controller = nil
        onReliefLoadedAction = nil
    }

    func attachStore(_ store: GroundReliefStore?) {
        currentStore = store
        controller?.attachStore(store, owner: self)
    }

    func detachStore() {
        currentStore = nil
        controller?.attachStore(nil, owner: self)
    }

    func handleReliefTileDidLoad() {
        controller?.notifyReliefLoaded()
        onReliefLoadedAction?()
    }
}
