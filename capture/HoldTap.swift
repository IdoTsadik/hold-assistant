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
//
// Stop early with Ctrl+C. The WAV file is closed cleanly either way.

import Foundation
import CoreAudio
import AudioToolbox
import AVFoundation
import Darwin

// MARK: - Small Core Audio helpers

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
    let status = AudioObjectGetPropertyData(object, &addr, 0, nil, &size, &value)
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
    var seconds: Double = 30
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
            print("Usage: holdtap [--list] [--pid N] [--mute] [--seconds N] [--out file.wav]")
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

    init(url: URL, format: AVAudioFormat) throws {
        file = try AVAudioFile(
            forWriting: url,
            settings: format.settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: format.isInterleaved
        )
    }

    func write(_ buffer: AVAudioPCMBuffer) {
        lock.lock(); defer { lock.unlock() }
        guard let file else { return }
        do { try file.write(from: buffer) } catch { fputs("write error: \(error)\n", stderr) }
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

// MARK: - Main

let options = parseArguments()

if options.list {
    listAudioProcesses()
    exit(0)
}

// 1. Describe the tap: all system audio, or a single process.
let tapDescription: CATapDescription
if let pid = options.pid {
    guard let object = processObject(for: pid) else {
        fail("process \(pid) is not known to Core Audio. Run --list first.")
    }
    tapDescription = CATapDescription(stereoMixdownOfProcesses: [object])
    print("Tapping process \(pid) (\(processName(pid: pid)))")
} else {
    tapDescription = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
    print("Tapping all system audio")
}
tapDescription.uuid = UUID()
tapDescription.name = "HoldTap"
tapDescription.muteBehavior = options.mute ? .mutedWhenTapped : .unmuted
if options.mute { print("Speakers will be muted while recording") }

// 2. Create the tap and read its audio format.
var tapID = AudioObjectID(kAudioObjectUnknown)
check(AudioHardwareCreateProcessTap(tapDescription, &tapID), "create process tap")

guard var streamDescription = getValue(tapID, kAudioTapPropertyFormat, AudioStreamBasicDescription()),
      let tapFormat = AVAudioFormat(streamDescription: &streamDescription) else {
    fail("could not read the tap format")
}
print("Tap format: \(Int(tapFormat.sampleRate)) Hz, \(tapFormat.channelCount) channels")

// 3. An aggregate device that contains the tap; we read audio from it.
guard let outputDevice = getValue(systemObject, kAudioHardwarePropertyDefaultSystemOutputDevice, AudioDeviceID(0)),
      let outputUID = getString(outputDevice, kAudioDevicePropertyDeviceUID) else {
    fail("could not find the default output device")
}

let aggregateDescription: [String: Any] = [
    kAudioAggregateDeviceNameKey: "HoldTap Aggregate",
    kAudioAggregateDeviceUIDKey: UUID().uuidString,
    kAudioAggregateDeviceMainSubDeviceKey: outputUID,
    kAudioAggregateDeviceIsPrivateKey: true,
    kAudioAggregateDeviceIsStackedKey: false,
    kAudioAggregateDeviceTapAutoStartKey: true,
    kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outputUID]],
    kAudioAggregateDeviceTapListKey: [[
        kAudioSubTapDriftCompensationKey: true,
        kAudioSubTapUIDKey: tapDescription.uuid.uuidString,
    ]],
]

var aggregateID = AudioObjectID(kAudioObjectUnknown)
check(AudioHardwareCreateAggregateDevice(aggregateDescription as CFDictionary, &aggregateID),
      "create aggregate device")

// 4. Output file.
let fileName = options.out ?? {
    let f = DateFormatter()
    f.dateFormat = "yyyyMMdd_HHmmss"
    return "call_\(f.string(from: Date())).wav"
}()
let outputURL = URL(fileURLWithPath: fileName)
let recorder: Recorder
do {
    recorder = try Recorder(url: outputURL, format: tapFormat)
} catch {
    fail("could not create \(fileName): \(error)")
}

// 5. Read audio from the aggregate device and write it to the file.
var ioProcID: AudioDeviceIOProcID?
let ioQueue = DispatchQueue(label: "holdtap.io", qos: .userInitiated)
check(AudioDeviceCreateIOProcIDWithBlock(&ioProcID, aggregateID, ioQueue) { _, inputData, _, _, _ in
    guard let buffer = AVAudioPCMBuffer(pcmFormat: tapFormat, bufferListNoCopy: inputData, deallocator: nil) else { return }
    recorder.write(buffer)
}, "create IO proc")
check(AudioDeviceStart(aggregateID, ioProcID), "start recording")

print("Recording to \(fileName) for \(Int(options.seconds))s. Ctrl+C to stop.\n")

// 6. Clean shutdown, on timeout or Ctrl+C.
var stopped = false
func stop() {
    guard !stopped else { return }
    stopped = true
    AudioDeviceStop(aggregateID, ioProcID)
    if let ioProcID { AudioDeviceDestroyIOProcID(aggregateID, ioProcID) }
    AudioHardwareDestroyAggregateDevice(aggregateID)
    AudioHardwareDestroyProcessTap(tapID)
    recorder.close()

    let seconds = Double(recorder.framesWritten) / tapFormat.sampleRate
    print("\n\nSaved \(fileName): \(String(format: "%.1f", seconds))s, peak level \(String(format: "%.3f", recorder.overallPeak))")
    if recorder.framesWritten == 0 {
        print("No audio frames arrived. Check System Settings > Privacy & Security > Screen & System Audio Recording,")
        print("and allow Terminal under \"System Audio Recording Only\". Then run again.")
    } else if recorder.overallPeak < 0.001 {
        print("The file is silent. Either nothing was playing, or Terminal lacks permission:")
        print("System Settings > Privacy & Security > Screen & System Audio Recording > System Audio Recording Only.")
    }
    exit(0)
}

signal(SIGINT, SIG_IGN)
let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigintSource.setEventHandler { stop() }
sigintSource.resume()

DispatchQueue.main.asyncAfter(deadline: .now() + options.seconds) { stop() }

// Live level meter, once per second.
let meter = DispatchSource.makeTimerSource(queue: .main)
meter.schedule(deadline: .now() + 1, repeating: 1)
var elapsed = 0
meter.setEventHandler {
    elapsed += 1
    let peak = recorder.readAndResetPeak()
    let bars = min(30, Int(peak * 60))
    let meterText = String(repeating: "█", count: bars) + String(repeating: " ", count: 30 - bars)
    print(String(format: "\r%4ds  |%@|  %.3f", elapsed, meterText, peak), terminator: "")
    fflush(stdout)
}
meter.resume()

dispatchMain()
