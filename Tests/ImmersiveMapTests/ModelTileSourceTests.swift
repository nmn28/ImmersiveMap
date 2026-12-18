// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Foundation
@testable import ImmersiveMap
import PMTiles
import ModelTileFormatTestSupport
import PMTilesTestSupport
import XCTest

/// The model tile source: a tile comes from the archive once and from the
/// disk after that. The archive is a file on disk here, read by the same
/// client that reads a remote one, so nothing reaches a network.
final class ModelTileSourceTests: XCTestCase {
    private static let tile = Tile(x: 9904, y: 5121, z: 14)
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ModelTileSourceTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    /// Writes an archive holding one model tile and returns its URL.
    private func writeArchive(tileType: PMTilesTileType = .unknown,
                              name: String = "models.pmtiles") throws -> (url: URL, tileData: Data) {
        let tileData = ModelTileFixture().serialized()
        var writer = PMTilesArchiveWriter()
        writer.tiles = [.init(z: Self.tile.z, x: Self.tile.x, y: Self.tile.y, data: tileData)]
        writer.tileType = tileType
        writer.minZoom = 14
        writer.maxZoom = 14
        let url = directory.appendingPathComponent(name)
        try writer.serializedData().write(to: url)
        return (url, tileData)
    }

    private func makeSource(archiveURL: URL,
                            diskCacheSizeInBytes: Int = 1 << 20,
                            clearsDiskCache: Bool = false) -> VersionedTileSource {
        VersionedTileSource(kind: .models,
                            archive: PMTilesArchiveClient(archiveURL: archiveURL,
                                                      requestHeaders: [:],
                                                      session: URLSession(configuration: .ephemeral),
                                                      tileType: .unknown),
                        cacheKey: archiveURL.absoluteString,
                        diskCacheSizeInBytes: diskCacheSizeInBytes,
                        clearsDiskCache: clearsDiskCache,
                        baseCachesDirectory: directory.appendingPathComponent("Caches"))
    }

    func testATileComesFromTheArchiveAndIsKeptOnDisk() async throws {
        let archive = try writeArchive()
        let source = makeSource(archiveURL: archive.url)

        let outcome = try await source.tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(archive.tileData, fileURL: nil),
                       "a tile fresh from the archive is in memory, and goes to the GPU from there")
        XCTAssertEqual(try Data(contentsOf: source.cacheFileURL(for: Self.tile)), archive.tileData,
                       "the disk keeps the tile decompressed, as the GPU takes it")
    }

    func testATileTheArchiveDoesNotHoldIsMissing() async throws {
        let source = makeSource(archiveURL: try writeArchive().url)

        let neighbour = try await source.tileBytes(Tile(x: 9905, y: 5121, z: 14))
        XCTAssertEqual(neighbour, .missing)
        let otherZoom = try await source.tileBytes(Tile(x: 4952, y: 2560, z: 13))
        XCTAssertEqual(otherZoom, .zoomMissing, "the archive's header holds zoom 14 alone")
    }

    /// A tile seen before needs no archive: with the archive gone, a new
    /// source of the same URL still answers it from the disk.
    func testACachedTileIsAnsweredWithoutTheArchive() async throws {
        let archive = try writeArchive()
        _ = try await makeSource(archiveURL: archive.url).tileBytes(Self.tile)
        try FileManager.default.removeItem(at: archive.url)

        let source = makeSource(archiveURL: archive.url)
        let outcome = try await source.tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(archive.tileData, fileURL: source.cacheFileURL(for: Self.tile)),
                       "a tile from the disk comes with its file, which the GPU's blocks are loaded from")
    }

    /// The cache belongs to an archive's URL: another archive does not
    /// read its tiles.
    func testAnotherArchiveDoesNotReadThisOnesCache() async throws {
        let first = try writeArchive(name: "models-1.pmtiles")
        _ = try await makeSource(archiveURL: first.url).tileBytes(Self.tile)

        let second = makeSource(archiveURL: directory.appendingPathComponent("models-2.pmtiles"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: second.cacheFileURL(for: Self.tile).path))
    }

    func testClearingTheDiskCacheRemovesTheKeptTiles() async throws {
        let archive = try writeArchive()
        let source = makeSource(archiveURL: archive.url)
        _ = try await source.tileBytes(Self.tile)
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.cacheFileURL(for: Self.tile).path))

        let cleared = makeSource(archiveURL: archive.url, clearsDiskCache: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: cleared.cacheFileURL(for: Self.tile).path))
    }

    func testClearingOneArchivesDiskCachePreservesSiblingArchive() async throws {
        let models = try writeArchive(name: "models.pmtiles")
        let landmarks = try writeArchive(name: "landmarks.pmtiles")

        let modelsSource = makeSource(archiveURL: models.url)
        let landmarksSource = makeSource(archiveURL: landmarks.url)
        _ = try await modelsSource.tileBytes(Self.tile)
        _ = try await landmarksSource.tileBytes(Self.tile)
        XCTAssertTrue(FileManager.default.fileExists(atPath: modelsSource.cacheFileURL(for: Self.tile).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: landmarksSource.cacheFileURL(for: Self.tile).path))

        let clearedLandmarks = makeSource(archiveURL: landmarks.url, clearsDiskCache: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: clearedLandmarks.cacheFileURL(for: Self.tile).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: modelsSource.cacheFileURL(for: Self.tile).path),
                      "Clearing one archive's disk cache must never wipe a sibling archive's directory")
    }

    func testADiscardedTileIsReadFromTheArchiveAgain() async throws {
        let archive = try writeArchive()
        let source = makeSource(archiveURL: archive.url)
        _ = try await source.tileBytes(Self.tile)
        try Data("not a tile".utf8).write(to: source.cacheFileURL(for: Self.tile))

        source.discardCachedTile(Self.tile)
        let outcome = try await source.tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(archive.tileData, fileURL: nil))
    }

    // MARK: - One name, uploaded again

    /// A host that answers range requests from whatever archive it holds
    /// now, under the ETag it gives that upload, or not at all.
    private final class ScriptedHost: @unchecked Sendable {
        let upload = Locked<(archive: Data, etag: String)>((Data(), ""))
        let isReachable = Locked(true)

        func client() -> PMTilesArchiveClient {
            let upload = self.upload
            let isReachable = self.isReachable
            return PMTilesArchiveClient(archiveURL: URL(string: "https://tiles.example.com/models.pmtiles")!,
                                        requestHeaders: [:],
                                        tileType: .unknown) { range, _ in
                guard isReachable.withLock({ $0 }) else {
                    throw PMTilesArchiveClient.Failure.network("unreachable")
                }
                let (archive, etag) = upload.withLock { $0 }
                let end = min(Int(range.upperBound), archive.count)
                let body = Int(range.lowerBound) < end ? archive.subdata(in: Int(range.lowerBound)..<end) : Data()
                return PMTilesArchiveClient.RangeResponse(statusCode: 206, headers: ["ETag": etag], body: body)
            }
        }
    }

    private func archive(holding model: String) -> (archive: Data, tileData: Data) {
        var fixture = ModelTileFixture()
        fixture.models = [ModelTileFixture.Model(id: model)]
        let tileData = fixture.serialized()
        var writer = PMTilesArchiveWriter()
        writer.tiles = [.init(z: Self.tile.z, x: Self.tile.x, y: Self.tile.y, data: tileData)]
        writer.tileType = .unknown
        writer.minZoom = 14
        writer.maxZoom = 14
        return (writer.serializedData(), tileData)
    }

    private func makeSource(host: ScriptedHost) -> VersionedTileSource {
        VersionedTileSource(kind: .models,
                            archive: host.client(),
                        cacheKey: "https://tiles.example.com/models.pmtiles",
                        diskCacheSizeInBytes: 1 << 20,
                        clearsDiskCache: false,
                        baseCachesDirectory: directory.appendingPathComponent("Caches"))
    }

    /// Waits for the source's housekeeping, which runs off the caller's
    /// thread, to reach a state.
    private func waitUntil(_ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(10)
        while condition() == false {
            guard Date() < deadline else {
                return XCTFail("The source's housekeeping did not finish")
            }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    /// An archive published under one fixed name is overwritten by the next
    /// bake. The tiles kept on disk are the old upload's: the new ETag
    /// leaves them behind, and the map shows the new models.
    func testAnArchiveUploadedAgainUnderTheSameNameIsReadAgain() async throws {
        let host = ScriptedHost()
        let first = archive(holding: "first-bake")
        host.upload.withLock { $0 = (first.archive, "\"etag-1\"") }
        let firstSource = makeSource(host: host)
        let firstOutcome = try await firstSource.tileBytes(Self.tile)
        XCTAssertEqual(firstOutcome, .tile(first.tileData, fileURL: nil))
        let firstFile = firstSource.cacheFileURL(for: Self.tile)
        XCTAssertTrue(FileManager.default.fileExists(atPath: firstFile.path))

        let second = archive(holding: "second-bake")
        host.upload.withLock { $0 = (second.archive, "\"etag-2\"") }
        let secondSource = makeSource(host: host)
        let secondOutcome = try await secondSource.tileBytes(Self.tile)
        XCTAssertEqual(secondOutcome, .tile(second.tileData, fileURL: nil), "the old upload's tile on disk must not answer")
        XCTAssertNotEqual(secondSource.cacheFileURL(for: Self.tile), firstFile)

        try await waitUntil { FileManager.default.fileExists(atPath: firstFile.path) == false }
    }

    /// With no network the ETag cannot be asked for: the upload seen last
    /// stands, and its tiles on disk still serve.
    func testWithoutANetworkTheLastUploadSeenStillServes() async throws {
        let host = ScriptedHost()
        let bake = archive(holding: "bake")
        host.upload.withLock { $0 = (bake.archive, "\"etag-1\"") }
        let online = makeSource(host: host)
        _ = try await online.tileBytes(Self.tile)
        let remembered = online.cacheFileURL(for: Self.tile)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(VersionedTileSource.currentVersionFileName)
        try await waitUntil { FileManager.default.fileExists(atPath: remembered.path) }

        host.isReachable.withLock { $0 = false }
        let offline = makeSource(host: host)
        let outcome = try await offline.tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(bake.tileData, fileURL: offline.cacheFileURL(for: Self.tile)))

        do {
            _ = try await offline.tileBytes(Tile(x: 9905, y: 5121, z: 14))
            XCTFail("a tile that is not on disk needs the archive")
        } catch {}
    }

    // MARK: - Tiles by address

    /// A host of tiles by address: the tile at its address, with an ETag,
    /// and every request it was asked, with the ETag it was asked with.
    private final class AddressedHost: @unchecked Sendable {
        /// The tile's bytes and ETag, nil for a tile with no models.
        let tile = Locked<(data: Data, etag: String)?>(nil)
        let isReachable = Locked(true)
        let asked = Locked<[(url: String, ifNoneMatch: String?)]>([])

        var fetcher: TileURLClient.Fetcher {
            { [self] url, headers in
                asked.withLock { $0.append((url.absoluteString, headers["If-None-Match"])) }
                guard isReachable.withLock({ $0 }) else {
                    throw PMTilesArchiveClient.Failure.network("unreachable")
                }
                guard let tile = tile.withLock({ $0 }) else {
                    return .init(statusCode: 204)
                }
                if headers["If-None-Match"] == tile.etag {
                    return .init(statusCode: 304, headers: ["ETag": tile.etag])
                }
                return .init(statusCode: 200, headers: ["ETag": tile.etag], body: tile.data)
            }
        }
    }

    /// A source of tiles by address, whose archive no test may read.
    private func makeSource(addressed host: AddressedHost) -> VersionedTileSource {
        VersionedTileSource(kind: .models,
                            archive: PMTilesArchiveClient(archiveURL: URL(string: "https://tiles.example.com/models.pmtiles")!,
                                                      requestHeaders: [:],
                                                      tileType: .unknown) { _, _ in
                            XCTFail("the archive of tiles by address is not read")
                            throw PMTilesArchiveClient.Failure.network("not read")
                        },
                        addresses: TileURLClient(template: "https://tiles.example.com/models/{z}/{x}/{y}.tile",
                                                 fetch: host.fetcher),
                        cacheKey: "https://tiles.example.com/models.pmtiles",
                        diskCacheSizeInBytes: 1 << 20,
                        clearsDiskCache: false,
                        baseCachesDirectory: directory.appendingPathComponent("Caches"))
    }

    /// A tile is asked of its address with nothing read before it, kept on
    /// disk, and not asked again in the session.
    func testATileComesFromItsAddressAlone() async throws {
        let host = AddressedHost()
        let bake = archive(holding: "bake")
        host.tile.withLock { $0 = (bake.tileData, "\"t1\"") }
        let source = makeSource(addressed: host)

        let first = try await source.tileBytes(Self.tile)
        XCTAssertEqual(first, .tile(bake.tileData, fileURL: nil))
        let again = try await source.tileBytes(Self.tile)
        XCTAssertEqual(again, .tile(bake.tileData, fileURL: source.cacheFileURL(for: Self.tile)))
        XCTAssertEqual(host.asked.withLock { $0.map(\.url) }, ["https://tiles.example.com/models/14/9904/5121.tile"])
        XCTAssertNil(host.asked.withLock { $0[0].ifNoneMatch }, "nothing on disk yet")
    }

    /// The models are baked at zooms 14, 15 and 16: another zoom is asked
    /// of no one.
    func testOnlyTheZoomsOfTheModelsAreAsked() async throws {
        let host = AddressedHost()
        let source = makeSource(addressed: host)

        let coarser = try await source.tileBytes(Tile(x: 4952, y: 2560, z: 13))
        XCTAssertEqual(coarser, .zoomMissing)
        let finer = try await source.tileBytes(Tile(x: 79232, y: 40968, z: 17))
        XCTAssertEqual(finer, .zoomMissing)
        XCTAssertTrue(host.asked.withLock { $0.isEmpty })
    }

    /// HTTP 204 is a tile with no models.
    func testATileWithNoContentHasNoModels() async throws {
        let host = AddressedHost()
        let source = makeSource(addressed: host)

        let outcome = try await source.tileBytes(Tile(x: 19808, y: 10242, z: 15))
        XCTAssertEqual(outcome, .missing)
    }

    /// In a later session the tile is asked with its ETag, and HTTP 304
    /// serves the copy on disk.
    func testATileUnchangedSinceItWasKeptComesFromTheDisk() async throws {
        let host = AddressedHost()
        let bake = archive(holding: "bake")
        host.tile.withLock { $0 = (bake.tileData, "\"t1\"") }
        _ = try await makeSource(addressed: host).tileBytes(Self.tile)

        let later = makeSource(addressed: host)
        let outcome = try await later.tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(bake.tileData, fileURL: later.cacheFileURL(for: Self.tile)))
        XCTAssertEqual(host.asked.withLock { $0.last?.ifNoneMatch }, "\"t1\"")
    }

    /// A tile baked again since it was kept comes anew, with its new ETag.
    func testATileChangedSinceItWasKeptComesAnew() async throws {
        let host = AddressedHost()
        let first = archive(holding: "first-bake")
        host.tile.withLock { $0 = (first.tileData, "\"t1\"") }
        _ = try await makeSource(addressed: host).tileBytes(Self.tile)

        let second = archive(holding: "second-bake")
        host.tile.withLock { $0 = (second.tileData, "\"t2\"") }
        let outcome = try await makeSource(addressed: host).tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(second.tileData, fileURL: nil))

        let third = makeSource(addressed: host)
        _ = try await third.tileBytes(Self.tile)
        XCTAssertEqual(host.asked.withLock { $0.last?.ifNoneMatch }, "\"t2\"", "the new ETag is kept")
    }

    /// A tile whose models are gone since it was kept is no longer drawn.
    func testATileEmptiedSinceItWasKeptIsDropped() async throws {
        let host = AddressedHost()
        host.tile.withLock { $0 = (self.archive(holding: "bake").tileData, "\"t1\"") }
        let first = makeSource(addressed: host)
        _ = try await first.tileBytes(Self.tile)

        host.tile.withLock { $0 = nil }
        let outcome = try await makeSource(addressed: host).tileBytes(Self.tile)
        XCTAssertEqual(outcome, .missing)
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.cacheFileURL(for: Self.tile).path))
    }

    /// With no network the copy on disk serves, and a tile not on disk is
    /// a failure to try again later.
    func testWithoutANetworkTheTilesOnDiskServe() async throws {
        let host = AddressedHost()
        let bake = archive(holding: "bake")
        host.tile.withLock { $0 = (bake.tileData, "\"t1\"") }
        _ = try await makeSource(addressed: host).tileBytes(Self.tile)

        host.isReachable.withLock { $0 = false }
        let offline = makeSource(addressed: host)
        let outcome = try await offline.tileBytes(Self.tile)
        XCTAssertEqual(outcome, .tile(bake.tileData, fileURL: offline.cacheFileURL(for: Self.tile)))
        do {
            _ = try await offline.tileBytes(Tile(x: 9905, y: 5121, z: 14))
            XCTFail("a tile that is not on disk needs the network")
        } catch {}
    }

    /// The tiles kept by the archive's uploads before are left behind.
    func testTheUploadsOfTheArchiveReadBeforeAreRemoved() async throws {
        let host = AddressedHost()
        let source = makeSource(addressed: host)
        let archiveDirectory = source.cacheFileURL(for: Self.tile).deletingLastPathComponent().deletingLastPathComponent()
        let old = archiveDirectory.appendingPathComponent(VersionedTileSource.versionName(of: "\"etag-1\""))
        try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)

        _ = makeSource(addressed: host)
        try await waitUntil { FileManager.default.fileExists(atPath: old.path) == false }
    }

    /// The hosted models alone have addresses: another archive's tiles are
    /// read out of it.
    func testOnlyTheHostedModelsHaveAddresses() {
        let hosted = ImmersiveMapSettings.day
        XCTAssertNotNil(hosted.modelArchive.tileURLTemplate)
        XCTAssertNil(hosted.modelArchive(URL(string: "https://tiles.example.com/models.pmtiles")!).modelArchive.tileURLTemplate)
        XCTAssertNil(hosted.modelArchive(nil).modelArchive.tileURLTemplate)
    }

    func testEachUploadHasADirectoryOfItsOwn() {
        XCTAssertNotEqual(VersionedTileSource.versionName(of: "\"etag-1\""), VersionedTileSource.versionName(of: "\"etag-2\""))
        XCTAssertEqual(VersionedTileSource.versionName(of: "\"etag-1\""), VersionedTileSource.versionName(of: "\"etag-1\""))
        XCTAssertEqual(VersionedTileSource.versionName(of: nil), VersionedTileSource.unversionedName)
        XCTAssertEqual(VersionedTileSource.versionName(of: ""), VersionedTileSource.unversionedName)
    }

    /// The map's own archive is not an archive of models: pointing the
    /// model archive at it is an error to report, not tiles to draw.
    func testAnArchiveOfMapTilesIsNotRead() async throws {
        let source = makeSource(archiveURL: try writeArchive(tileType: .mvt).url)

        do {
            _ = try await source.tileBytes(Self.tile)
            XCTFail("an archive of map tiles was read as models")
        } catch let failure as PMTilesArchiveClient.Failure {
            guard case .archiveUnreadable = failure else {
                return XCTFail("expected an unreadable archive, got \(failure)")
            }
        }
    }

    /// The quota trims the least recently read tiles first.
    func testTrimmingRemovesTheLeastRecentlyReadFirst() throws {
        let cache = directory.appendingPathComponent("trim")
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        for (index, name) in ["old", "middle", "new"].enumerated() {
            let url = cache.appendingPathComponent("\(name).immt")
            try Data(repeating: 1, count: 1000).write(to: url)
            try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSince1970: 1_000_000 + Double(index) * 1000)],
                                                  ofItemAtPath: url.path)
        }

        VersionedTileSource.trim(directory: cache, toByteCount: 2500, pathExtension: "immt")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: cache.path).sorted(),
                       ["middle.immt", "new.immt"])

        VersionedTileSource.trim(directory: cache, toByteCount: 2500, pathExtension: "immt")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: cache.path).count, 2,
                       "inside the quota nothing goes")
    }

    // MARK: - Signed CloudFront addressed templates

    func testSignedCloudFrontTemplatePreservesQueryStringOnTileSubstitution() async throws {
        let tile = Tile(x: 5243, y: 12663, z: 15)
        let template = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1"
        let expectedURL = "https://assets.endure.health/tiles/models/v7/15/5243/12663.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1"

        let host = AddressedHost()
        let tileData = ModelTileFixture().serialized()
        host.tile.withLock { $0 = (tileData, "\"v7-e1\"") }

        let client = TileURLClient(template: template, fetch: host.fetcher)
        XCTAssertEqual(client.url(for: tile)?.absoluteString, expectedURL)

        let source = ModelTileSource(addresses: client,
                                     diskCacheSizeInBytes: 1 << 20,
                                     clearsDiskCache: false,
                                     baseCachesDirectory: directory.appendingPathComponent("Caches"))
        let outcome = try await source.tileBytes(tile)
        XCTAssertEqual(outcome, .tile(tileData, fileURL: nil))
        XCTAssertEqual(host.asked.withLock { $0.map(\.url) }, [expectedURL])

        // CloudFront custom-policy base64 alphabet (-, _, ~) also survives intact.
        let realistic = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=eyJTdGF0ZW1lbnQiOlt7fV19__&Signature=aB3-cD4~eF5_&Key-Pair-Id=K2EXAMPLE123"
        let realisticClient = TileURLClient(template: realistic, fetch: host.fetcher)
        XCTAssertEqual(
            realisticClient.url(for: tile)?.absoluteString,
            "https://assets.endure.health/tiles/models/v7/15/5243/12663.tile?Policy=eyJTdGF0ZW1lbnQiOlt7fV19__&Signature=aB3-cD4~eF5_&Key-Pair-Id=K2EXAMPLE123"
        )
    }

    func testRotatingSignedQueryStringsShareSameETagDiskCacheKeyAndHit304() async throws {
        let tile = Tile(x: 5243, y: 12663, z: 15)
        let signedP1 = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1"
        let signedP2 = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=P2&Signature=S2&Key-Pair-Id=K1"

        let host = AddressedHost()
        let tileData = ModelTileFixture().serialized()
        host.tile.withLock { $0 = (tileData, "\"v7-etag-1\"") }

        let client1 = TileURLClient(template: signedP1, fetch: host.fetcher)
        let client2 = TileURLClient(template: signedP2, fetch: host.fetcher)
        XCTAssertEqual(client1.cacheKey(for: tile),
                       "https://assets.endure.health/tiles/models/v7/15/5243/12663.tile")
        XCTAssertEqual(client1.cacheKey(for: tile), client2.cacheKey(for: tile),
                       "Rotating CloudFront signatures must map to the same ETag cache key")

        let cachesDir = directory.appendingPathComponent("Caches")
        let source1 = ModelTileSource(addresses: client1,
                                      diskCacheSizeInBytes: 1 << 20,
                                      clearsDiskCache: false,
                                      baseCachesDirectory: cachesDir)
        let source2 = ModelTileSource(addresses: client2,
                                      diskCacheSizeInBytes: 1 << 20,
                                      clearsDiskCache: false,
                                      baseCachesDirectory: cachesDir)

        XCTAssertEqual(source1.cacheFileURL(for: tile), source2.cacheFileURL(for: tile),
                       "Disk cache path must strip signed query strings")
        XCTAssertEqual(source1.etagFileURL(for: tile), source2.etagFileURL(for: tile),
                       "ETag sidecar path must strip signed query strings")

        // First fetch under Policy=P1 stores tile + ETag on disk.
        let first = try await source1.tileBytes(tile)
        XCTAssertEqual(first, .tile(tileData, fileURL: nil))
        XCTAssertEqual(host.asked.withLock { $0.last?.url },
                       "https://assets.endure.health/tiles/models/v7/15/5243/12663.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1")
        XCTAssertNil(host.asked.withLock { $0.last?.ifNoneMatch })

        // Second session after CloudFront signature refresh (Policy=P2) sends
        // the cached ETag via If-None-Match and serves the disk copy on HTTP 304.
        let second = try await source2.tileBytes(tile)
        XCTAssertEqual(second, .tile(tileData, fileURL: source2.cacheFileURL(for: tile)))
        XCTAssertEqual(host.asked.withLock { $0.last?.url },
                       "https://assets.endure.health/tiles/models/v7/15/5243/12663.tile?Policy=P2&Signature=S2&Key-Pair-Id=K1")
        XCTAssertEqual(host.asked.withLock { $0.last?.ifNoneMatch }, "\"v7-etag-1\"")
    }

    func testSignedAddressedSourceHandles200And204And304AndFailsLoudlyOnErrors() async throws {
        let tile = Tile(x: 5243, y: 12663, z: 15)
        let emptyTile = Tile(x: 5244, y: 12663, z: 15)
        let template = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1"
        let cachesDir = directory.appendingPathComponent("Caches")

        let host = AddressedHost()
        let tileData = ModelTileFixture().serialized()
        host.tile.withLock { $0 = (tileData, "\"t-200\"") }

        let source200 = ModelTileSource(addresses: TileURLClient(template: template, fetch: host.fetcher),
                                        diskCacheSizeInBytes: 1 << 20,
                                        clearsDiskCache: false,
                                        baseCachesDirectory: cachesDir)
        let outcome200 = try await source200.tileBytes(tile)
        XCTAssertEqual(outcome200, .tile(tileData, fileURL: nil))

        // 304 on new source serves cached tile from disk.
        let source304 = ModelTileSource(addresses: TileURLClient(template: template, fetch: host.fetcher),
                                        diskCacheSizeInBytes: 1 << 20,
                                        clearsDiskCache: false,
                                        baseCachesDirectory: cachesDir)
        let outcome304 = try await source304.tileBytes(tile)
        XCTAssertEqual(outcome304, .tile(tileData, fileURL: source304.cacheFileURL(for: tile)))

        // 204 returns .missing.
        host.tile.withLock { $0 = nil }
        let outcome204 = try await source304.tileBytes(emptyTile)
        XCTAssertEqual(outcome204, .missing)

        // HTTP 403 (expired signature) and HTTP 500 on an uncached tile MUST fail loudly.
        for statusCode in [403, 500] {
            let failingSource = ModelTileSource(
                addresses: TileURLClient(template: template) { _, _ in
                    .init(statusCode: statusCode, body: Data("denied".utf8))
                },
                diskCacheSizeInBytes: 1 << 20,
                clearsDiskCache: false,
                baseCachesDirectory: directory.appendingPathComponent("Failing-\(statusCode)")
            )
            do {
                _ = try await failingSource.tileBytes(tile)
                XCTFail("HTTP \(statusCode) must throw loudly, not silently fall back")
            } catch let failure as PMTilesArchiveClient.Failure {
                XCTAssertEqual(failure, .http(statusCode: statusCode, body: Data("denied".utf8), retryAfter: nil))
            }
        }

        // Network failure on an uncached tile MUST fail loudly.
        let offlineSource = ModelTileSource(
            addresses: TileURLClient(template: template) { _, _ in
                throw PMTilesArchiveClient.Failure.network("offline")
            },
            diskCacheSizeInBytes: 1 << 20,
            clearsDiskCache: false,
            baseCachesDirectory: directory.appendingPathComponent("OfflineUncached")
        )
        do {
            _ = try await offlineSource.tileBytes(tile)
            XCTFail("network error on an uncached tile must throw loudly")
        } catch let failure as PMTilesArchiveClient.Failure {
            XCTAssertEqual(failure, .network("offline"))
        }

        // Malformed URL template MUST fail loudly before issuing any request.
        let badTemplateSource = ModelTileSource(
            addresses: TileURLClient(template: "not a valid url {z}/{x}/{y}") { _, _ in
                XCTFail("invalid template must fail before issuing a request")
                return .init(statusCode: 200)
            },
            diskCacheSizeInBytes: 1 << 20,
            clearsDiskCache: false,
            baseCachesDirectory: directory.appendingPathComponent("BadTemplate")
        )
        do {
            _ = try await badTemplateSource.tileBytes(tile)
            XCTFail("invalid URL template must throw loudly")
        } catch let failure as PMTilesArchiveClient.Failure {
            guard case .archiveUnreadable = failure else {
                return XCTFail("expected archiveUnreadable, got \(failure)")
            }
        }
    }

    func testAddressedModelAndLandmarkTemplatesSettingsAndCacheIsolation() {
        let modelsP1 = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1"
        let modelsP2 = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=P2&Signature=S2&Key-Pair-Id=K1"
        let landmarksP1 = "https://assets.endure.health/tiles/landmarks/v7/{z}/{x}/{y}.tile?Policy=P1&Signature=S1&Key-Pair-Id=K1"

        let configured = ImmersiveMapSettings.day
            .modelTileURLTemplate(modelsP1, headers: ["X-Test": "1"])
            .landmarkTileURLTemplate(landmarksP1)

        XCTAssertNil(configured.modelArchive.archiveURL)
        XCTAssertNil(configured.modelArchive.landmarkArchiveURL)
        XCTAssertEqual(configured.modelArchive.modelTileURLTemplate, modelsP1)
        XCTAssertEqual(configured.modelArchive.tileURLTemplate, modelsP1)
        XCTAssertEqual(configured.modelArchive.landmarkTileURLTemplate, landmarksP1)
        XCTAssertEqual(configured.modelArchive.requestHeaders, ["X-Test": "1"])

        // Rotating a signed template stays out of withDrawing(of:) so RenderPersistentContext recreates the store.
        let rotated = configured.modelTileURLTemplate(modelsP2, headers: ["X-Test": "1"])
        XCTAssertNotEqual(configured.modelArchive.withDrawing(of: rotated.modelArchive), rotated.modelArchive)

        // Switching back to PMTiles archives clears the explicit templates cleanly.
        let pmtilesURL = URL(string: "https://assets.endure.health/tiles/models/v6/models.pmtiles")!
        let landmarkPMTilesURL = URL(string: "https://assets.endure.health/tiles/landmarks/v6/landmarks.pmtiles")!
        let backToPMTiles = configured
            .modelArchive(pmtilesURL)
            .landmarkArchive(landmarkPMTilesURL)
        XCTAssertEqual(backToPMTiles.modelArchive.archiveURL, pmtilesURL)
        XCTAssertNil(backToPMTiles.modelArchive.modelTileURLTemplate)
        XCTAssertNil(backToPMTiles.modelArchive.tileURLTemplate)
        XCTAssertEqual(backToPMTiles.modelArchive.landmarkArchiveURL, landmarkPMTilesURL)
        XCTAssertNil(backToPMTiles.modelArchive.landmarkTileURLTemplate)

        // Models v7 and landmarks v7 use isolated disk cache directories.
        let cachesDir = directory.appendingPathComponent("Caches")
        let modelsSource = ModelTileSource(addresses: TileURLClient(template: modelsP1) { _, _ in .init(statusCode: 204) },
                                           diskCacheSizeInBytes: 1 << 20,
                                           clearsDiskCache: false,
                                           baseCachesDirectory: cachesDir)
        let landmarksSource = ModelTileSource(addresses: TileURLClient(template: landmarksP1) { _, _ in .init(statusCode: 204) },
                                              diskCacheSizeInBytes: 1 << 20,
                                              clearsDiskCache: false,
                                              baseCachesDirectory: cachesDir)
        XCTAssertNotEqual(modelsSource.cacheFileURL(for: Self.tile), landmarksSource.cacheFileURL(for: Self.tile),
                          "Models and landmarks templates must keep isolated disk caches")
    }
}
