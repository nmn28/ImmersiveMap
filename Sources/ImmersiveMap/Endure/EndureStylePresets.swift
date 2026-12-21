// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Foundation
import simd

/// Built-in Endure 2D/3D map style presets matching Endure's verified MapLibre
/// Protomaps color palettes (light, dark, white, black, grayscale, ancientLight, ancientDark).
public enum EndureMapStylePreset: String, CaseIterable, Sendable {
    case light
    case dark
    case white
    case black
    case grayscale
    case ancientLight
    case ancientDark

    /// True for dark-theme presets that start from `ImmersiveMapStyleFile.night`.
    public var isDark: Bool {
        switch self {
        case .dark, .black, .ancientDark:
            return true
        case .light, .white, .grayscale, .ancientLight:
            return false
        }
    }

    /// True for antique parchment presets that hide modern roads, buildings, and POIs.
    public var isAncient: Bool {
        self == .ancientLight || self == .ancientDark
    }

    /// Builds a complete `ImmersiveMapSettings` instance by loading the shipped
    /// `ImmersiveMapStyleFile.day` or `.night` base style and patching its theme
    /// colors & feature visibility live.
    public func makeSettings() throws -> ImmersiveMapSettings {
        let baseFile: ImmersiveMapStyleFile = isDark ? .night : .day
        let base = try baseFile.settings()
        return applying(to: base)
    }

    /// Patches an existing `ImmersiveMapSettings` instance with this preset's
    /// verified colors, scene atmosphere, and (for ancient presets) modern layer hiding.
    public func applying(to base: ImmersiveMapSettings) -> ImmersiveMapSettings {
        let palette = EndureStylePalette.palette(for: self)
        var settings = base.mapTheme { theme in
            // Ground & natural landuse colors.
            theme.layers.land = palette.earth
            theme.layers.water = palette.water
            theme.layers.wood = palette.wood
            theme.layers.grass = palette.park
            theme.layers.farmland = palette.farmland
            theme.layers.ice = palette.ice
            theme.layers.sand = palette.sand
            theme.layers.wetland = palette.wetland
            theme.layers.residential = palette.residential
            theme.layers.industrial = palette.industrial
            theme.layers.boundary = palette.boundary
            theme.layers.aeroway = palette.aeroway

            // Biomes harmonize with the preset's earth/park tones on zoomed-out globe views.
            theme.layers.biomes.tropicalMoistForest = palette.wood
            theme.layers.biomes.tropicalDryForest = palette.wood
            theme.layers.biomes.tropicalConiferForest = palette.wood
            theme.layers.biomes.temperateBroadleafForest = palette.wood
            theme.layers.biomes.temperateConiferForest = palette.wood
            theme.layers.biomes.borealForest = palette.wood
            theme.layers.biomes.tropicalGrassland = palette.park
            theme.layers.biomes.temperateGrassland = palette.park
            theme.layers.biomes.floodedGrassland = palette.wetland
            theme.layers.biomes.montaneGrassland = palette.farmland
            theme.layers.biomes.tundra = palette.ice
            theme.layers.biomes.mediterraneanScrub = palette.farmland
            theme.layers.biomes.desert = palette.sand
            theme.layers.biomes.mangrove = palette.wetland
            theme.layers.biomes.forestCover = palette.wood
            theme.layers.biomes.farmlandCover = palette.farmland
            theme.layers.biomes.barrenCover = palette.sand

            // Buildings & roads.
            theme.features.buildingFillColor = palette.buildings
            theme.layers.roads.motorway = palette.roadMajor
            theme.layers.roads.trunk = palette.roadMajor
            theme.layers.roads.primary = palette.roadArterial
            theme.layers.roads.secondary = palette.roadArterial
            theme.layers.roads.tertiary = palette.roadArterial
            theme.layers.roads.minor = palette.roadMinor
            theme.layers.roads.service = palette.roadMinor
            theme.layers.roads.path = palette.roadPath
            theme.layers.roads.rail = palette.rail
            theme.layers.roads.marking = palette.roadMarking
            theme.layers.overviewRoads.major = palette.roadMajor
            theme.layers.overviewRoads.minor = palette.roadMinor

            // Trees palette matches preset greenery.
            theme.layers.trees.palette = ImmersiveMapTreePalette(
                crownColor: palette.wood.map { SIMD3<Float>($0.x, $0.y, $0.z) },
                crownShadeColor: palette.wood.map { SIMD3<Float>($0.x * 0.78, $0.y * 0.78, $0.z * 0.78) },
                trunkColor: isDark ? [0.22, 0.19, 0.16] : [0.42, 0.34, 0.26]
            )

            // Label colors match preset contrast.
            theme.labels.city.fillColor = palette.labelPrimary
            theme.labels.city.strokeColor = palette.labelHalo
            theme.labels.town.fillColor = palette.labelPrimary
            theme.labels.town.strokeColor = palette.labelHalo
            theme.labels.district.fillColor = palette.labelSecondary
            theme.labels.district.strokeColor = palette.labelHalo
            theme.labels.country.fillColor = palette.labelPrimary
            theme.labels.country.strokeColor = palette.labelHalo
            theme.labels.region.fillColor = palette.labelSecondary
            theme.labels.region.strokeColor = palette.labelHalo
            theme.labels.road.fillColor = palette.labelSecondary
            theme.labels.road.strokeColor = palette.labelHalo
            theme.labels.poi.fillColor = palette.labelSecondary
            theme.labels.poi.strokeColor = palette.labelHalo
            theme.labels.water.fillColor = palette.waterLabel
            theme.labels.water.strokeColor = palette.labelHalo
            theme.labels.addressFillColor = palette.labelSecondary

            if isAncient {
                // Hide modern roads, overview roads, extruded/flat buildings, and POIs.
                theme.features.buildingExtrusion = false
                theme.features.buildingFillColor = [0, 0, 0, 0]
                theme.roadMetrics.minimumTileZoom = ProtomapsBasemapTheme.RoadClassValues(
                    motorway: 99,
                    trunk: 99,
                    primary: 99,
                    secondary: 99,
                    tertiary: 99,
                    minor: 99,
                    service: 99,
                    path: 99,
                    other: 99
                )
                theme.layers.overviewRoads.maximumTileZoom = -1
                theme.layers.roads.rail = [0, 0, 0, 0]
                theme.layers.roads.marking = [0, 0, 0, 0]
                theme.layers.aeroway = palette.earth
                theme.layers.trees.wood = nil
                theme.layers.trees.park = nil
                theme.layers.trees.mapped = nil
                theme.labelVisibility.poiMinimumZoom = 99
                theme.labelVisibility.addressMinimumZoom = 99
                theme.labelOpacity = ImmersiveMapLabelOpacity(names: 0.85, pois: 0.0)
            }
        }

        // Harmonize horizon/ground fog with the preset background.
        settings.scene.fog.horizonColor = palette.fog
        settings.scene.groundFog.color = palette.fog
        settings.scene.fog.skyColor = palette.sky
        settings.scene.atmosphere.color = palette.sky
        return settings
    }
}

public extension ImmersiveMapSettings {
    /// Convenience factory building `ImmersiveMapSettings` from an `EndureMapStylePreset`.
    static func endurePreset(_ preset: EndureMapStylePreset) throws -> ImmersiveMapSettings {
        try preset.makeSettings()
    }
}

// MARK: - Verified MapLibre Protomaps Hex Palettes

private struct EndureStylePalette {
    let earth: ImmersiveMapRGBACurve
    let water: ImmersiveMapRGBACurve
    let park: ImmersiveMapRGBACurve
    let wood: ImmersiveMapRGBACurve
    let farmland: ImmersiveMapRGBACurve
    let ice: ImmersiveMapRGBACurve
    let sand: ImmersiveMapRGBACurve
    let wetland: ImmersiveMapRGBACurve
    let residential: ImmersiveMapRGBACurve
    let industrial: ImmersiveMapRGBACurve
    let boundary: ImmersiveMapRGBACurve
    let aeroway: ImmersiveMapRGBACurve
    let buildings: ImmersiveMapRGBACurve
    let roadMajor: ImmersiveMapRGBACurve
    let roadArterial: ImmersiveMapRGBACurve
    let roadMinor: ImmersiveMapRGBACurve
    let roadPath: ImmersiveMapRGBACurve
    let rail: ImmersiveMapRGBACurve
    let roadMarking: ImmersiveMapRGBACurve
    let labelPrimary: ImmersiveMapRGBCurve
    let labelSecondary: ImmersiveMapRGBCurve
    let labelHalo: ImmersiveMapRGBCurve
    let waterLabel: ImmersiveMapRGBCurve
    let fog: ImmersiveMapRGBCurve
    let sky: ImmersiveMapRGBCurve

    static func rgba(_ hex: UInt32, alpha: Float = 1.0) -> ImmersiveMapRGBACurve {
        let r = Float((hex >> 16) & 0xFF) / 255.0
        let g = Float((hex >> 8) & 0xFF) / 255.0
        let b = Float(hex & 0xFF) / 255.0
        return ImmersiveMapRGBACurve(SIMD4<Float>(r, g, b, alpha))
    }

    static func rgb(_ hex: UInt32) -> ImmersiveMapRGBCurve {
        let r = Float((hex >> 16) & 0xFF) / 255.0
        let g = Float((hex >> 8) & 0xFF) / 255.0
        let b = Float(hex & 0xFF) / 255.0
        return ImmersiveMapRGBCurve(SIMD3<Float>(r, g, b))
    }

    static func palette(for preset: EndureMapStylePreset) -> EndureStylePalette {
        switch preset {
        case .light:
            // Verified MapLibre Protomaps light palette:
            // earth #e2dfda, water #80deea, park #9cd3b4, buildings #cccccc, roads #ffffff/#ebebeb
            return EndureStylePalette(
                earth: rgba(0xe2dfda),
                water: rgba(0x80deea),
                park: rgba(0x99d2bb),
                wood: rgba(0xa0d9a0),
                farmland: rgba(0x9cd3b4),
                ice: rgba(0xf0f4f7),
                sand: rgba(0xe8e4d0),
                wetland: rgba(0x9cd3b4),
                residential: rgba(0xe2dfda),
                industrial: rgba(0xd1dde1),
                boundary: rgba(0xadadad, alpha: 0.9),
                aeroway: rgba(0xd5d1cb),
                buildings: rgba(0xcccccc),
                roadMajor: rgba(0xffffff),
                roadArterial: rgba(0xffffff),
                roadMinor: rgba(0xebebeb),
                roadPath: rgba(0xebebeb),
                rail: rgba(0xa7b1b3),
                roadMarking: rgba(0xc6ccd6),
                labelPrimary: rgb(0x2b2b2b),
                labelSecondary: rgb(0x555555),
                labelHalo: rgb(0xfaf8f5),
                waterLabel: rgb(0x2d6b78),
                fog: rgb(0xe8eef2),
                sky: rgb(0x7fb4e8)
            )

        case .dark:
            // Verified MapLibre Protomaps dark palette with distinct nocturnal landcover & markings:
            // earth #1a1d24, water #243447, park/grass #223b2c, wood #1b3025, markings #7c8290
            return EndureStylePalette(
                earth: rgba(0x1a1d24),
                water: rgba(0x243447),
                park: rgba(0x223b2c),
                wood: rgba(0x1b3025),
                farmland: rgba(0x233426),
                ice: rgba(0x2c323b),
                sand: rgba(0x32302a),
                wetland: rgba(0x1c3631),
                residential: rgba(0x1f222a),
                industrial: rgba(0x23262f),
                boundary: rgba(0x5b6374),
                aeroway: rgba(0x2a2a2a),
                buildings: rgba(0x262b36),
                roadMajor: rgba(0x474747),
                roadArterial: rgba(0x3d3d3d),
                roadMinor: rgba(0x333333),
                roadPath: rgba(0x333333),
                rail: rgba(0x525866),
                roadMarking: rgba(0x7c8290),
                labelPrimary: rgb(0xe5e5e5),
                labelSecondary: rgb(0xa8a8a8),
                labelHalo: rgb(0x141414),
                waterLabel: rgb(0x8899b5),
                fog: rgb(0x181a20),
                sky: rgb(0x0c111d)
            )

        case .white:
            return EndureStylePalette(
                earth: rgba(0xffffff),
                water: rgba(0xdce6f0),
                park: rgba(0xeaf2ec),
                wood: rgba(0xe2ede5),
                farmland: rgba(0xf3f5f0),
                ice: rgba(0xf8fafc),
                sand: rgba(0xf7f5ef),
                wetland: rgba(0xe6eff0),
                residential: rgba(0xf7f7f7),
                industrial: rgba(0xf2f2f2),
                boundary: rgba(0xc8cdd4),
                aeroway: rgba(0xefefef),
                buildings: rgba(0xe4e6ea),
                roadMajor: rgba(0xd5d9e0),
                roadArterial: rgba(0xd5d9e0),
                roadMinor: rgba(0xe6e9ee),
                roadPath: rgba(0xedeff2),
                rail: rgba(0xc7cbd1),
                roadMarking: rgba(0xc5c9d0),
                labelPrimary: rgb(0x1f242b),
                labelSecondary: rgb(0x5c6470),
                labelHalo: rgb(0xffffff),
                waterLabel: rgb(0x5a7896),
                fog: rgb(0xf4f7fa),
                sky: rgb(0xcbdcf0)
            )

        case .black:
            return EndureStylePalette(
                earth: rgba(0x000000),
                water: rgba(0x0d1117),
                park: rgba(0x0b1410),
                wood: rgba(0x09110d),
                farmland: rgba(0x0a0d0a),
                ice: rgba(0x14181e),
                sand: rgba(0x12100d),
                wetland: rgba(0x0b1416),
                residential: rgba(0x080808),
                industrial: rgba(0x0a0a0a),
                boundary: rgba(0x3a3a3a),
                aeroway: rgba(0x111111),
                buildings: rgba(0x161616),
                roadMajor: rgba(0x2c2c2c),
                roadArterial: rgba(0x2c2c2c),
                roadMinor: rgba(0x1f1f1f),
                roadPath: rgba(0x171717),
                rail: rgba(0x303030),
                roadMarking: rgba(0x383838),
                labelPrimary: rgb(0xd8d8d8),
                labelSecondary: rgb(0x8c8c8c),
                labelHalo: rgb(0x000000),
                waterLabel: rgb(0x5c728a),
                fog: rgb(0x06080c),
                sky: rgb(0x03050a)
            )

        case .grayscale:
            return EndureStylePalette(
                earth: rgba(0xe0e0e0),
                water: rgba(0xb8b8b8),
                park: rgba(0xcfcfcf),
                wood: rgba(0xc6c6c6),
                farmland: rgba(0xd8d8d8),
                ice: rgba(0xededed),
                sand: rgba(0xdcdcdc),
                wetland: rgba(0xc8c8c8),
                residential: rgba(0xd8d8d8),
                industrial: rgba(0xd2d2d2),
                boundary: rgba(0x8e8e8e),
                aeroway: rgba(0xd4d4d4),
                buildings: rgba(0xc2c2c2),
                roadMajor: rgba(0xffffff),
                roadArterial: rgba(0xffffff),
                roadMinor: rgba(0xeeeeee),
                roadPath: rgba(0xd6d6d6),
                rail: rgba(0xa8a8a8),
                roadMarking: rgba(0xc8c8c8),
                labelPrimary: rgb(0x262626),
                labelSecondary: rgb(0x595959),
                labelHalo: rgb(0xf5f5f5),
                waterLabel: rgb(0x4d4d4d),
                fog: rgb(0xe5e5e5),
                sky: rgb(0xcccccc)
            )

        case .ancientLight:
            // Verified antique parchment palette: earth #efe5d2, water #c4d6dc (modern roads/buildings/POIs hidden)
            return EndureStylePalette(
                earth: rgba(0xefe5d2),
                water: rgba(0xc4d6dc),
                park: rgba(0xded9bf),
                wood: rgba(0xd5d1b4),
                farmland: rgba(0xe8dec7),
                ice: rgba(0xf3eee2),
                sand: rgba(0xe8d9bc),
                wetland: rgba(0xcfd8cb),
                residential: rgba(0xefe5d2),
                industrial: rgba(0xefe5d2),
                boundary: rgba(0x9c8669, alpha: 0.65),
                aeroway: rgba(0xefe5d2),
                buildings: rgba(0x000000, alpha: 0.0),
                roadMajor: rgba(0x000000, alpha: 0.0),
                roadArterial: rgba(0x000000, alpha: 0.0),
                roadMinor: rgba(0x000000, alpha: 0.0),
                roadPath: rgba(0x000000, alpha: 0.0),
                rail: rgba(0x000000, alpha: 0.0),
                roadMarking: rgba(0x000000, alpha: 0.0),
                labelPrimary: rgb(0x3f3021),
                labelSecondary: rgb(0x6b563e),
                labelHalo: rgb(0xf5ecdc),
                waterLabel: rgb(0x3f606e),
                fog: rgb(0xebe2d0),
                sky: rgb(0xd4ccb8)
            )

        case .ancientDark:
            // Verified antique dark obsidian palette: earth #12151b, water #0a121a (modern roads/buildings/POIs hidden)
            return EndureStylePalette(
                earth: rgba(0x12151b),
                water: rgba(0x0a121a),
                park: rgba(0x171f1c),
                wood: rgba(0x141c19),
                farmland: rgba(0x15181d),
                ice: rgba(0x1d232c),
                sand: rgba(0x1b1916),
                wetland: rgba(0x111a1d),
                residential: rgba(0x12151b),
                industrial: rgba(0x12151b),
                boundary: rgba(0x6e624d, alpha: 0.55),
                aeroway: rgba(0x12151b),
                buildings: rgba(0x000000, alpha: 0.0),
                roadMajor: rgba(0x000000, alpha: 0.0),
                roadArterial: rgba(0x000000, alpha: 0.0),
                roadMinor: rgba(0x000000, alpha: 0.0),
                roadPath: rgba(0x000000, alpha: 0.0),
                rail: rgba(0x000000, alpha: 0.0),
                roadMarking: rgba(0x000000, alpha: 0.0),
                labelPrimary: rgb(0xd9ccb2),
                labelSecondary: rgb(0x9b8e75),
                labelHalo: rgb(0x0d1016),
                waterLabel: rgb(0x628099),
                fog: rgb(0x101319),
                sky: rgb(0x070a10)
            )
        }
    }
}
