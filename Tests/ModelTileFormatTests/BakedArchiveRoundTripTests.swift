// Copyright (c) 2025-2026 Endure Health.
// SPDX-License-Identifier: MIT

import Foundation
import ModelTileFormat
@testable import PMTiles
import XCTest

/// Verifies that tiles and PMTiles v3 archives produced by the Rust
/// `model-archive-baker` (`bake-models`) decode cleanly through Swift's
/// `PMTiles` and `ModelTileFormat` readers and pass every geometry, block
/// alignment, and conflict-resolution invariant.
final class BakedArchiveRoundTripTests: XCTestCase {
    func testRustBakedFixtureTileDecodesAndPassesGeometryCheck() throws {
        let fixtureURL = try XCTUnwrap(
            Bundle.module.url(forResource: "baked_gherkin_z14.immt", withExtension: "gz", subdirectory: "Fixtures"),
            "missing Rust-baked fixture tile in ModelTileFormatTests/Fixtures"
        )
        let compressed = try Data(contentsOf: fixtureURL)
        let raw = try PMTilesGzip.decompress(compressed, compression: .gzip)
        let contents = try ModelTileContents(decoding: raw)

        XCTAssertEqual([contents.zoom, contents.x, contents.y], [14, 8188, 5447])
        XCTAssertEqual(contents.models.map(\.id), ["lmk_polygonia_gherkin_tower"])
        XCTAssertEqual(contents.models[0].latitude, 51.5145, accuracy: 0.01)
        XCTAssertEqual(contents.models[0].longitude, -0.0803, accuracy: 0.01)
        XCTAssertTrue(contents.models[0].altitudeMeters.isFinite)
        XCTAssertFalse(contents.models[0].replacedBuildings.isEmpty, "auto-resolved replaced buildings must be present")
        XCTAssertGreaterThan(contents.vertexCount, 0)
        XCTAssertGreaterThan(contents.indexCount, 0)
        XCTAssertEqual(contents.texture.blockEdge, 8)
        XCTAssertGreaterThanOrEqual(contents.texture.layerCount, 1)
        XCTAssertEqual(contents.textureRange.count, contents.texture.byteCount)

        for offset in [contents.vertexRange.lowerBound, contents.indexRange.lowerBound,
                       contents.textureRange.lowerBound, raw.count] {
            XCTAssertEqual(offset % ModelTileContents.blockAlignment, 0,
                           "GPU block offset \(offset) must be 16 KiB aligned")
        }

        try raw.withUnsafeBytes { bytes in
            try contents.checkGeometry(
                vertices: UnsafeRawBufferPointer(rebasing: bytes[contents.vertexRange]),
                indices: UnsafeRawBufferPointer(rebasing: bytes[contents.indexRange])
            )
        }
    }

    /// When `BAKED_MODEL_ARCHIVE_PATH` is set (e.g. `/Volumes/EndureUE/model-archive/v1/models.pmtiles`),
    /// verifies EVERY tile in the baked PMTiles v3 archive decodes through `PMTiles` + `ModelTileContents`
    /// and passes `checkGeometry`, block alignment, Endure landmark presence, and upstream conflict removal.
    func testEveryTileInBakedPMTilesArchiveDecodesAndPassesGeometryCheck() throws {
        guard let archivePath = ProcessInfo.processInfo.environment["BAKED_MODEL_ARCHIVE_PATH"],
              archivePath.isEmpty == false else {
            throw XCTSkip("Set BAKED_MODEL_ARCHIVE_PATH to verify a full baked models.pmtiles archive")
        }

        let url = URL(fileURLWithPath: archivePath)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        guard let headerData = try handle.read(upToCount: PMTilesHeader.byteCount) else {
            return XCTFail("failed to read PMTiles header")
        }
        let header = try PMTilesHeader(parsing: headerData, tileType: .unknown)
        XCTAssertTrue(header.isClustered)
        XCTAssertEqual(header.internalCompression, .gzip)
        XCTAssertEqual(header.tileCompression, .gzip)
        XCTAssertEqual(header.minZoom, 14)
        XCTAssertEqual(header.maxZoom, 16)
        XCTAssertLessThanOrEqual(PMTilesHeader.byteCount + Int(header.rootDirectoryLength),
                                 PMTilesHeader.initialFetchByteCount,
                                 "root directory must fit in initial 16 KiB fetch")

        try handle.seek(toOffset: header.rootDirectoryOffset)
        let rootCompressed = try XCTUnwrap(try handle.read(upToCount: Int(header.rootDirectoryLength)))
        let rootRaw = try PMTilesGzip.decompress(rootCompressed, compression: header.internalCompression)
        let directory = try PMTilesDirectory(decoding: rootRaw)
        XCTAssertEqual(directory.entries.count, Int(header.tileEntryCount))

        var tilesByZoom: [Int: Int] = [:]
        var gherkinZooms = Set<Int>()
        var endureLibertyZooms = Set<Int>()
        var upstreamLibertyZooms = Set<Int>()

        for entry in directory.entries {
            XCTAssertFalse(entry.isLeafPointer, "expected flat root directory without leaf pointers")
            let range = header.tileDataRange(for: entry)
            try handle.seek(toOffset: range.lowerBound)
            let tileCompressed = try XCTUnwrap(try handle.read(upToCount: Int(range.upperBound - range.lowerBound)))
            let tileRaw = try PMTilesGzip.decompress(tileCompressed, compression: header.tileCompression)
            XCTAssertLessThanOrEqual(tileRaw.count, PMTilesWriter.maximumTileByteCount)

            let contents = try ModelTileContents(decoding: tileRaw)
            tilesByZoom[contents.zoom, default: 0] += 1

            for offset in [contents.vertexRange.lowerBound, contents.indexRange.lowerBound,
                           contents.textureRange.lowerBound, tileRaw.count] {
                XCTAssertEqual(offset % ModelTileContents.blockAlignment, 0)
            }
            try tileRaw.withUnsafeBytes { bytes in
                try contents.checkGeometry(
                    vertices: UnsafeRawBufferPointer(rebasing: bytes[contents.vertexRange]),
                    indices: UnsafeRawBufferPointer(rebasing: bytes[contents.indexRange])
                )
            }
            for model in contents.models {
                if model.id == "lmk_polygonia_gherkin_tower" {
                    gherkinZooms.insert(contents.zoom)
                }
                if model.id == "lmk_lowpoly_statue_of_liberty" {
                    endureLibertyZooms.insert(contents.zoom)
                }
                if model.id == "9644-12322-statue-of-liberty" {
                    upstreamLibertyZooms.insert(contents.zoom)
                }
            }
        }

        XCTAssertEqual(gherkinZooms, [14, 15, 16])
        XCTAssertEqual(endureLibertyZooms, [14, 15, 16])
        XCTAssertTrue(upstreamLibertyZooms.isEmpty,
                      "conflicting upstream Statue of Liberty must be dropped at all zooms, found at \(upstreamLibertyZooms)")
        print("Swift verified all \(directory.entries.count) tiles in \(archivePath): \(tilesByZoom.sorted { $0.key < $1.key })")
    }
}
