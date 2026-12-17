// HoldTap.swift
// Step 1 of the hold assistant: capture the audio of a phone call that is
// relayed from the iPhone to this Mac, using Core Audio process taps
// (macOS 14.2+). No virtual audio driver is needed.
//
// Build:
//   swiftc -O -swift-version 5 HoldTap.swift -o holdtap
//
// Usage:
//   ./holdtap --list                      list processes that use audio (run during a call)
//   ./holdtap --seconds 60                record ALL system audio for 60s
//   ./holdtap --pid 1234 --seconds 60     record only the audio of process 1234
//   ./holdtap --mute --seconds 60         record, and silence the speakers meanwhile
//   ./holdtap --out my_call.wav ...       choose the output file name
//   ./holdtap --pid N --mute --stream     stream 16 kHz mono 16-bit PCM to stdout
//                                         (for the Python brain); runs until Ctrl+C
//                                         unless --seconds is given. Add --out to
//                                         also keep a WAV copy.
//
// Stop early with Ctrl+C. The WAV file is closed cleanly either way.
// Status messages go to stderr, so stdout carries only audio in --stream mode.

import Foundation
import CoreAudio
import AudioToolbox
import AVFoundation
import Darwin

// MARK: - Small Core Audio helpers

func log(_ message: String, terminator: String = "\n") {
    fputs(message + terminator, stderr)
}

func fail(_ message: String) -> Never {
    fputs("Error: \(message)\n", stderr)
    exit(1)
}

func check(_ status: OSStatus, _ what: String) {
    if status != noErr { fail("\(what) failed (OSStatus \(status))") }
}

func address(_ selector: AudioObjectPropertySelector) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
}

let systemObject = AudioObjectID(kAudioObjectSystemObject)

func getValue<T>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, _ initial: T) -> T? {
    var addr = address(selector)
    var size = UInt32(MemoryLayout<T>.size)
    var value = initial
    let status = withUnsafeMutablePointer(to: &value) {
        AudioObjectGetPropertyData(object, &addr, 0, nil, &size, $0)
    }
    return status == noErr ? value : nil
}

func getString(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
    var addr = address(selector)
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    var value: Unmanaged<CFString>? = nil
    let status = AudioObjectGetPropertyData(object, &addr, 0, nil, &size, &value)
    guard status == noErr, let v = value else { return nil }
    return v.takeRetainedValue() as String
}

func getObjectList(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> [AudioObjectID] {
    var addr = address(selector)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(object, &addr, 0, nil, &size) == noErr else { return [] }
    let count = Int(size) / MemoryLayout<AudioObjectID>.size
    guard count > 0 else { return [] }
    var list = [AudioObjectID](repeating: 0, count: count)
    guard AudioObjectGetPropertyData(object, &addr, 0, nil, &size, &list) == noErr else { return [] }
    return list
}

func processName(pid: pid_t) -> String {
    var buffer = [CChar](repeating: 0, count: 4096)
    let length = proc_pidpath(pid, &buffer, UInt32(buffer.count))
    guard length > 0 else { return "?" }
    return (String(cString: buffer) as NSString).lastPathComponent
}

func processObject(for pid: pid_t) -> AudioObjectID? {
    var addr = address(kAudioHardwarePropertyTranslatePIDToProcessObject)
    var pidValue = pid
    var object = AudioObjectID(kAudioObjectUnknown)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    let status = AudioObjectGetPropertyData(
        systemObject, &addr,
        UInt32(MemoryLayout<pid_t>.size), &pidValue,
        &size, &object
    )
    guard status == noErr, object != kAudioObjectUnknown else { return nil }
    return object
}

// MARK: - Arguments

struct Options {
    var list = false
    var pid: pid_t? = nil
    var mute = false
    var stream = false
    var seconds: Double? = nil
    var out: String? = nil
}

func parseArguments() -> Options {
    var options = Options()
    var args = Array(CommandLine.arguments.dropFirst())
    while !args.isEmpty {
        let arg = args.removeFirst()
        switch arg {
        case "--list": options.list = true
        case "--mute": options.mute = true
        case "--stream": options.stream = true
        case "--pid":
            guard let v = args.first, let p = Int32(v) else { fail("--pid needs a number") }
            options.pid = p; args.removeFirst()
        case "--seconds":
            guard let v = args.first, let s = Double(v) else { fail("--seconds needs a number") }
            options.seconds = s; args.removeFirst()
        case "--out":
            guard let v = args.first else { fail("--out needs a file name") }
            options.out = v; args.removeFirst()
        case "-h", "--help":
            print("Usage: holdtap [--list] [--pid N] [--mute] [--stream] [--seconds N] [--out file.wav]")
            exit(0)
        default:
            fail("unknown argument \(arg)")
        }
    }
    return options
}

// MARK: - --list: which processes are producing audio right now

func listAudioProcesses() {
    let processes = getObjectList(systemObject, kAudioHardwarePropertyProcessObjectList)
    print(String(format: "%-8@ %-8@ %-32@ %@", "PID", "OUTPUT", "NAME", "BUNDLE ID"))
    for object in processes {
        let pid = getValue(object, kAudioProcessPropertyPID, pid_t(0)) ?? 0
        let running = (getValue(object, kAudioProcessPropertyIsRunningOutput, UInt32(0)) ?? 0) != 0
        let bundle = getString(object, kAudioProcessPropertyBundleID) ?? ""
        let name = processName(pid: pid)
        print(String(format: "%-8d %-8@ %-32@ %@", pid, running ? "YES" : "-", name, bundle))
    }
    print("\nProcesses marked YES are playing audio right now. Run this during a call to find the call process.")
}

// MARK: - Recorder

final class Recorder {
    private var file: AVAudioFile?
    private let lock = NSLock()
    private var peakSinceLastRead: Float = 0
    private(set) var overallPeak: Float = 0
    private(set) var framesWritten: AVAudioFramePosition = 0

    /// url == nil: no file is written; levels and frame counts are still tracked.
    init(url: URL?, format: AVAudioFormat) throws {
        if let url {
            file = try AVAudioFile(
                forWriting: url,
                settings: format.settings,
                commonFormat: .pcmFormatFloat32,
                interleaved: format.isInterleaved
            )
        }
    }

    func write(_ buffer: AVAudioPCMBuffer) {
        lock.lock(); defer { lock.unlock() }
        if let file {
            do { try file.write(from: buffer) } catch { fputs("write error: \(error)\n", stderr) }
        }
        framesWritten += AVAudioFramePosition(buffer.frameLength)

        // Peak level, for the live meter.
        if let data = buffer.floatChannelData {
            let channels = buffer.format.isInterleaved ? 1 : Int(buffer.format.channelCount)
            let samples = buffer.format.isInterleaved
                ? Int(buffer.frameLength) * Int(buffer.format.channelCount)
                : Int(buffer.frameLength)
            for c in 0..<channels {
                for i in 0..<samples {
                    let v = abs(data[c][i])
                    if v > peakSinceLastRead { peakSinceLastRead = v }
                }
            }
            if peakSinceLastRead > overallPeak { overallPeak = peakSinceLastRead }
        }
    }

    func readAndResetPeak() -> Float {
        lock.lock(); defer { lock.unlock() }
        let p = peakSinceLastRead
        peakSinceLastRead = 0
        return p
    }

    func close() {
        lock.lock(); defer { lock.unlock() }
        file = nil // AVAudioFile finalizes the WAV header when released
    }
}

// MARK: - Tap session (tap + aggregate device + IO proc), swappable while running

/// One Core Audio tap with its own aggregate device. Muting is fixed when a tap is
/// created, so to mute or unmute during a call we start a second session with the
/// other setting, make it the active one, and only then stop the first. Audio from
/// a session that is not active is ignored, so nothing is lost or duplicated.
final class TapSession {
    let id = UUID()
    let muted: Bool
    let format: AVAudioFormat
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?

    init(processes: [AudioObjectID]?, muted: Bool, queue: DispatchQueue,
         handler: @escaping (UUID, AVAudioPCMBuffer) -> Void) {
        self.muted = muted
        let description = processes.map { CATapDescription(stereoMixdownOfProcesses: $0) }
            ?? CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        description.uuid = UUID()
        description.name = "HoldTap"
        description.muteBehavior = muted ? .mutedWhenTapped : .unmuted
        var newTap = AudioObjectID(kAudioObjectUnknown)
        check(AudioHardwareCreateProcessTap(description, &newTap), "create process tap")

        guard var asbd = getValue(newTap, kAudioTapPropertyFormat, AudioStreamBasicDescription()),
              let tapFormat = AVAudioFormat(streamDescription: &asbd) else {
            fail("could not read the tap format")
        }

        guard let outputDevice = getValue(systemObject, kAudioHardwarePropertyDefaultSystemOutputDevice, AudioDeviceID(0)),
              let outputUID = getString(outputDevice, kAudioDevicePropertyDeviceUID) else {
            fail("could not find the default output device")
        }
        let aggregate: [String: Any] = [
            kAudioAggregateDeviceNameKey: "HoldTap Aggregate",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceMainSubDeviceKey: outputUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
            kAudioAggregateDeviceTapListKey: [[
                kAudioSubTapDriftCompensationKey: true,
                kAudioSubTapUIDKey: description.uuid.uuidString,
            ]],
        ]
        var newAggregate = AudioObjectID(kAudioObjectUnknown)
        check(AudioHardwareCreateAggregateDevice(aggregate as CFDictionary, &newAggregate),
              "create aggregate device")

        // All stored properties are set from here on, so self can be used.
        format = tapFormat
        tapID = newTap
        aggregateID = newAggregate

        let sessionID = id
        let fmt = tapFormat
        check(AudioDeviceCreateIOProcIDWithBlock(&ioProcID, aggregateID, queue) { _, inputData, _, _, _ in
            guard let buffer = AVAudioPCMBuffer(pcmFormat: fmt, bufferListNoCopy: inputData, deallocator: nil) else { return }
            handler(sessionID, buffer)
        }, "create IO proc")
        check(AudioDeviceStart(aggregateID, ioProcID), "start recording")
    }

    func stop() {
        AudioDeviceStop(aggregateID, ioProcID)
        if let ioProcID { AudioDeviceDestroyIOProcID(aggregateID, ioProcID) }
        AudioHardwareDestroyAggregateDevice(aggregateID)
        AudioHardwareDestroyProcessTap(tapID)
    }
}

// MARK: - Stream to stdout (--stream): 16 kHz mono 16-bit PCM

final class Streamer {
    let converter: AVAudioConverter
    let outFormat: AVAudioFormat
    private(set) var failed = false

    init?(from inFormat: AVAudioFormat) {
        guard let out = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000,
                                      channels: 1, interleaved: true),
              let conv = AVAudioConverter(from: inFormat, to: out) else { return nil }
        outFormat = out
        converter = conv
    }

    /// Returns false once stdout is closed (the reader went away).
    func send(_ buffer: AVAudioPCMBuffer) -> Bool {
        guard !failed else { return false }
        let ratio = outFormat.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return true }

        var supplied = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if supplied {
                status.pointee = .noDataNow   // keep the resampler state for the next block
                return nil
            }
            supplied = true
            status.pointee = .haveData
            return buffer
        }
        if let error { log("convert error: \(error)"); return true }

        guard out.frameLength > 0, let samples = out.int16ChannelData?[0] else { return true }
        var bytesLeft = Int(out.frameLength) * MemoryLayout<Int16>.size
        var pointer = UnsafeRawPointer(samples)
        while bytesLeft > 0 {
            let written = Darwin.write(STDOUT_FILENO, pointer, bytesLeft)
            if written <= 0 { failed = true; return false }
            bytesLeft -= written
            pointer = pointer.advanced(by: written)
        }
        return true
    }
}


// MARK: - Main

let options = parseArguments()

if options.list {
    listAudioProcesses()
    exit(0)
}

// Which audio to tap: one process, or all system audio.
var tapProcesses: [AudioObjectID]? = nil
if let pid = options.pid {
    guard let object = processObject(for: pid) else {
        fail("process \(pid) is not known to Core Audio. Run --list first.")
    }
    tapProcesses = [object]
    log("Tapping process \(pid) (\(processName(pid: pid)))")
} else {
    log("Tapping all system audio")
}

var recorder: Recorder? = nil
var streamer: Streamer? = nil
var activeSessionID: UUID? = nil
var pendingSessionID: UUID? = nil        // new tap after a mute switch, waiting for its first audio
var retiringSession: TapSession? = nil
let routingLock = NSLock()
let ioQueue = DispatchQueue(label: "holdtap.io", qos: .userInitiated)
var stopped = false

func deliver(_ sessionID: UUID, _ buffer: AVAudioPCMBuffer) {
    routingLock.lock()
    if sessionID == pendingSessionID {
        // The new tap has audio: switch to it now, so the stream has no gap.
        activeSessionID = sessionID
        pendingSessionID = nil
        if let old = retiringSession {
            retiringSession = nil
            DispatchQueue.main.async { old.stop() }
        }
    }
    let isActive = sessionID == activeSessionID
    routingLock.unlock()
    guard isActive, let recorder else { return }
    recorder.write(buffer)
    if let streamer, !streamer.send(buffer) {
        DispatchQueue.main.async { stop() }
    }
}

var session = TapSession(processes: tapProcesses, muted: options.mute, queue: ioQueue, handler: deliver)
let tapFormat = session.format
log("Tap format: \(Int(tapFormat.sampleRate)) Hz, \(tapFormat.channelCount) channels")
if options.mute { log("Speakers muted for the call (SIGUSR1 unmutes, SIGUSR2 mutes again)") }

// Output file. In --stream mode a file is written only when --out is given.
let fileName: String? = options.out ?? (options.stream ? nil : {
    let f = DateFormatter()
    f.dateFormat = "yyyyMMdd_HHmmss"
    return "call_\(f.string(from: Date())).wav"
}())
do {
    recorder = try Recorder(url: fileName.map { URL(fileURLWithPath: $0) }, format: tapFormat)
} catch {
    fail("could not create \(fileName ?? "file"): \(error)")
}

if options.stream {
    if isatty(STDOUT_FILENO) != 0 {
        fail("--stream writes raw audio to stdout; pipe it into the monitor, e.g. ... --stream | uv run python brain/monitor.py")
    }
    signal(SIGPIPE, SIG_IGN)
    guard let s = Streamer(from: tapFormat) else { fail("could not create the 16 kHz converter") }
    streamer = s
    log("Streaming 16 kHz mono 16-bit PCM to stdout")
}

routingLock.lock(); activeSessionID = session.id; routingLock.unlock()

/// Switch muting while running, without a gap: start the new session, keep using
/// the old one until the new one delivers its first audio, then retire the old one.
/// (Switching at once left a ~70 ms hole in the 2026-12-17 recording.)
func setMuted(_ muted: Bool) {
    guard !stopped, session.muted != muted else { return }
    let next = TapSession(processes: tapProcesses, muted: muted, queue: ioQueue, handler: deliver)
    routingLock.lock()
    if pendingSessionID != nil {
        // Switched again before the previous new tap delivered: drop that one,
        // keep the still-active old one until `next` delivers.
        let unused = session
        DispatchQueue.main.async { unused.stop() }
    } else {
        retiringSession = session
    }
    pendingSessionID = next.id
    routingLock.unlock()
    session = next
    log(muted ? "[holdtap] call muted on the speakers" : "[holdtap] call audible on the speakers")
}

let duration = options.seconds ?? (options.stream ? nil : 30)
var plan = fileName.map { "Recording to \($0)" } ?? "Streaming"
plan += duration.map { " for \(Int($0))s." } ?? " until Ctrl+C."
log(plan + (duration != nil ? " Ctrl+C to stop." : "") + "\n")

// Clean shutdown, on timeout, Ctrl+C, closing the window, or when the reader goes away.
func stop() {
    guard !stopped else { return }
    stopped = true
    routingLock.lock()
    activeSessionID = nil
    pendingSessionID = nil
    let retiring = retiringSession
    retiringSession = nil
    routingLock.unlock()
    retiring?.stop()
    session.stop()
    guard let recorder else { exit(0) }
    recorder.close()

    let seconds = Double(recorder.framesWritten) / tapFormat.sampleRate
    let what = fileName.map { "Saved \($0)" } ?? "Captured"
    log("\n\n\(what): \(String(format: "%.1f", seconds))s, peak level \(String(format: "%.3f", recorder.overallPeak))")
    if recorder.framesWritten == 0 {
        log("No audio frames arrived. Check System Settings > Privacy & Security > Screen & System Audio Recording,")
        log("and allow Terminal under \"System Audio Recording Only\". Then run again.")
    } else if recorder.overallPeak < 0.001 {
        log("The audio is silent. Either nothing was playing, or Terminal lacks permission:")
        log("System Settings > Privacy & Security > Screen & System Audio Recording > System Audio Recording Only.")
    }
    exit(0)
}

// Ctrl+C, closing the Terminal window, or "Terminate" all stop cleanly,
// so the WAV header is always finalized. SIGUSR1 / SIGUSR2 unmute / mute the call.
var signalSources: [DispatchSourceSignal] = []
let handlers: [(Int32, () -> Void)] = [
    (SIGINT, { stop() }), (SIGTERM, { stop() }), (SIGHUP, { stop() }),
    (SIGUSR1, { setMuted(false) }), (SIGUSR2, { setMuted(true) }),
]
for (sig, action) in handlers {
    signal(sig, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
    source.setEventHandler(handler: action)
    source.resume()
    signalSources.append(source)
}

if let duration {
    DispatchQueue.main.asyncAfter(deadline: .now() + duration) { stop() }
}

// Live level meter, once per second (not in --stream mode: the monitor prints there).
var meter: DispatchSourceTimer? = nil
var elapsed = 0
if !options.stream {
    let timer = DispatchSource.makeTimerSource(queue: .main)
    timer.schedule(deadline: .now() + 1, repeating: 1)
    timer.setEventHandler {
        elapsed += 1
        let peak = recorder?.readAndResetPeak() ?? 0
        let bars = min(30, Int(peak * 60))
        let meterText = String(repeating: "█", count: bars) + String(repeating: " ", count: 30 - bars)
        log(String(format: "\r%4ds  |%@|  %.3f", elapsed, meterText, peak), terminator: "")
    }
    timer.resume()
    meter = timer
}

dispatchMain()
