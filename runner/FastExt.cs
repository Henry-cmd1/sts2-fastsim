// Added to the headless runner by sts2-fastsim (setup_fast.py). Not part of upstream sts2-cli.
//
// What it adds:
//  * One runner process serves any number of games and save loads: start_run / load_save on a
//    process that already ran something first throw the old simulator away (RunManager cleanup +
//    a new RunSimulator), so callers can keep warm processes instead of paying .NET start-up and
//    JIT for every rollout.
//  * In-memory checkpoints: write_continue_save / load_save accept "mem:<name>" paths.
//  * batch: run a list of commands in one round trip and return only the last state
//    (optionally a short hash of every intermediate state, for exactness checks).
//  * ping (fence for process pools), reset, fast_info.
//  * Windows: 1 ms timer resolution, so the runner's Thread.Sleep(1..10) polling waits sleep for
//    what they ask instead of a full 15.6 ms scheduler tick.
//  * STS2_QUIET=1 drops the runner's own stderr logging; STS2_SLEEP_SCALE scales its long
//    (>= 50 ms) fixed waits (default 1 = unchanged).
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2Headless;

internal static class FastExt
{
    public static readonly ConcurrentDictionary<string, string> Snapshots = new();
    /// <summary>The simulator now serving commands (handlers of older ones ignore game events).</summary>
    public static RunSimulator? Active;
    public static int PurgedStale;
    public static readonly bool Quiet = Environment.GetEnvironmentVariable("STS2_QUIET") == "1";
    public static readonly double SleepScale = ParseScale();
    private static readonly Stopwatch Uptime = Stopwatch.StartNew();
    private static bool _used;
    private static int _runs;
    private static int _resets;

    private static readonly JsonSerializerOptions HashOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
    };

    private static double ParseScale()
    {
        var raw = Environment.GetEnvironmentVariable("STS2_SLEEP_SCALE");
        return double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out var s) && s >= 0 ? s : 1.0;
    }

    [DllImport("winmm.dll")]
    private static extern uint timeBeginPeriod(uint period);

    public static void Init()
    {
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("STS2_TIMER") != "0")
        {
            try { timeBeginPeriod(1); } catch { /* not fatal */ }
        }
    }

    /// <summary>
    /// Multiplier for the runner's polling-loop iteration caps (STS2_PATIENCE, default 20). The
    /// upstream loops give background game tasks ~1-3 s, then carry on and report whatever state
    /// exists; under full CPU load a task can still be running then, and the reply (and the run)
    /// depends on timing. With patience the loops still end the moment their condition holds, so
    /// nothing changes when the machine is idle; they only wait longer before giving up.
    /// </summary>
    public static readonly int Patience = int.TryParse(Environment.GetEnvironmentVariable("STS2_PATIENCE"), out var p) && p >= 1 ? p : 1;
    public static readonly bool SettleOn = Environment.GetEnvironmentVariable("STS2_SETTLE") == "1";

    // ----- background game tasks -----
    private static Task? _bg;

    public static Task Track(Task task)
    {
        _bg = task;
        return task;
    }

    /// <summary>After a prompt was answered (bundle, card selection, reward): wait until the tracked
    /// background task (the event, rest-site or shop action that asked) finishes or asks again.
    /// Without this the reply can describe the state in the middle of its continuation.</summary>
    public static readonly bool SettleSelOn = Environment.GetEnvironmentVariable("STS2_SETTLE_SEL") != "0";

    /// <summary>Opt-in (STS2_KD_FIX=1, or STS2_ENDTURN_SEL=1): a card selection the enemy turn asks for (Knowledge Demon) ends
    /// end_turn's wait loops, so the prompt is returned instead of timing out into a forced game_over.</summary>
    public static readonly bool EndTurnSelOn = Environment.GetEnvironmentVariable("STS2_KD_FIX") == "1"
        || Environment.GetEnvironmentVariable("STS2_ENDTURN_SEL") == "1";

    public static bool EndTurnPrompt(bool pending) => EndTurnSelOn && pending;

    /// <summary>Card-selection / reward answers: default ON (the async effect lands before the reply, as in a warm process).</summary>
    public static void SettleSel(Func<bool> prompted, Action pump)
    {
        if (SettleSelOn) SettleCore(prompted, pump);
    }

    public static void SettleBg(Func<bool> prompted, Action pump)
    {
        if (SettleOn) SettleCore(prompted, pump);
    }

    private static void SettleCore(Func<bool> prompted, Action pump)
    {
        var task = _bg;
        if (task == null) return;
        var sw = Stopwatch.StartNew();
        while (!task.IsCompleted && !prompted() && sw.ElapsedMilliseconds < 5000)
        {
            pump();
            if (task.IsCompleted || prompted()) break;
            Thread.Sleep(1);
        }
        pump();
    }

    // ----- stale card selector -----
    private static object? _previousSelector;

    private static object? SelectorOf(RunSimulator sim) =>
        typeof(RunSimulator).GetField("_cardSelector", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)?.GetValue(sim);

    /// <summary>Remove every reference to `target` reachable from the game assembly's statics.</summary>
    public static int Purge(object target)
    {
        var removed = 0;
        var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
        Type?[] types;
        try { types = asm.GetTypes(); }
        catch (System.Reflection.ReflectionTypeLoadException e) { types = e.Types; }
        foreach (var type in types)
        {
            if (type == null || type.IsGenericTypeDefinition || type.ContainsGenericParameters || type.Namespace == "Sts2Headless") continue;
            System.Reflection.FieldInfo[] fields;
            try { fields = type.GetFields(StaticFields); } catch { continue; }
            foreach (var f in fields)
            {
                if (f.IsLiteral) continue;
                object? v;
                try { v = f.GetValue(null); } catch { continue; }
                if (ReferenceEquals(v, target))
                {
                    if (!f.IsInitOnly) { try { f.SetValue(null, null); removed++; Err($"[FAST] purged static {type.FullName}::{f.Name}"); } catch { } }
                    continue;
                }
                removed += PurgeIn(v, target, 3, seen, asm, $"{type.FullName}::{f.Name}");
            }
        }
        return removed;
    }

    private static int PurgeIn(object? v, object target, int depth, HashSet<object> seen, System.Reflection.Assembly asm, string where)
    {
        if (v == null || depth <= 0) return 0;
        var t = v.GetType();
        if (t.IsPrimitive || t.IsEnum || v is string || t.IsValueType || v is Delegate || v is Type || v is System.Reflection.MemberInfo) return 0;
        if (!seen.Add(v)) return 0;
        var removed = 0;
        if (t.IsGenericType && (t.GetGenericTypeDefinition() == typeof(AsyncLocal<>) || t.GetGenericTypeDefinition() == typeof(ThreadLocal<>)))
        {
            var prop = t.GetProperty("Value");
            try
            {
                var cur = prop?.GetValue(v);
                if (ReferenceEquals(cur, target)) { prop!.SetValue(v, null); Err($"[FAST] purged {where} (Value)"); return 1; }
                return PurgeIn(cur, target, depth - 1, seen, asm, where + ".Value");
            }
            catch { return 0; }
        }
        if (v is System.Collections.IEnumerable items && !(v is string))
        {
            var n = 0;
            var hit = false;
            var list = new List<object?>();
            try { foreach (var item in items) { if (n++ > 5000) break; list.Add(item); } } catch { return 0; }
            foreach (var item in list)
            {
                if (ReferenceEquals(item, target)) hit = true;
                else removed += PurgeIn(item, target, depth - 1, seen, asm, where + "[]");
            }
            if (hit)
            {
                try
                {
                    if (t.IsGenericType && (t.GetGenericTypeDefinition() == typeof(Stack<>) || t.GetGenericTypeDefinition() == typeof(Queue<>)))
                    {
                        var isStack = t.GetGenericTypeDefinition() == typeof(Stack<>);
                        var keep = list.Where(x => !ReferenceEquals(x, target)).ToList();
                        if (isStack) keep.Reverse();
                        t.GetMethod("Clear")!.Invoke(v, null);
                        var addM = t.GetMethod(isStack ? "Push" : "Enqueue")!;
                        foreach (var x in keep) addM.Invoke(v, new[] { x });
                        removed++; Err($"[FAST] purged {where} (stack/queue)");
                    }
                    else
                    {
                        var remove = t.GetMethod("Remove", new[] { typeof(object) })
                                  ?? t.GetInterfaces().Select(i => i.GetMethod("Remove")).FirstOrDefault(m => m != null);
                        if (remove != null) { remove.Invoke(v, new[] { target }); removed++; Err($"[FAST] purged {where} (collection)"); }
                        else Err($"[FAST] could not purge {where}: {t.Name} has no Remove");
                    }
                }
                catch (Exception ex) { Err($"[FAST] purge failed at {where}: {ex.GetType().Name}"); }
            }
            return removed;
        }
        if (t.Assembly != asm) return 0;
        foreach (var f in t.GetFields(InstanceFields))
        {
            object? fv;
            try { fv = f.GetValue(v); } catch { continue; }
            if (ReferenceEquals(fv, target))
            {
                if (!f.IsInitOnly) { try { f.SetValue(v, null); removed++; Err($"[FAST] purged {where}.{f.Name}"); } catch { } }
            }
            else removed += PurgeIn(fv, target, depth - 1, seen, asm, where + "." + f.Name);
        }
        return removed;
    }

    // ----- reload diagnostics: flatten the run state so a live game and a reloaded one can be diffed -----

    public static Dictionary<string, string> Flatten(object? root, int depth)
    {
        var result = new Dictionary<string, string>();
        var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
        FlattenInto(root, "RunState", depth, result, new HashSet<object>(ReferenceEqualityComparer.Instance), asm);
        return result;
    }

    private static void FlattenInto(object? v, string path, int depth, Dictionary<string, string> result, HashSet<object> seen, System.Reflection.Assembly asm)
    {
        if (result.Count > 20000) return;
        if (v == null) { result[path] = "null"; return; }
        var t = v.GetType();
        if (t.IsPrimitive || t.IsEnum || v is string || v is decimal) { result[path] = v.ToString() ?? ""; return; }
        if (v is Delegate || v is Type || v is System.Reflection.MemberInfo) return;
        if (!t.IsValueType && !seen.Add(v)) { result[path] = "<seen>"; return; }
        if (v is System.Collections.IEnumerable e && !(v is string))
        {
            var n = 0;
            foreach (var item in e)
            {
                if (n >= 60) break;
                FlattenInto(item, $"{path}[{n}]", depth - 1, result, seen, asm);
                n++;
            }
            result[path + ".count"] = n.ToString();
            return;
        }
        if (depth <= 0) { result[path] = t.Name; return; }
        if (t.Assembly != asm && !t.IsValueType) { result[path] = t.Name; return; }
        foreach (var f in t.GetFields(InstanceFields))
        {
            object? fv;
            try { fv = f.GetValue(v); } catch { continue; }
            FlattenInto(fv, path + "." + f.Name, depth - 1, result, seen, asm);
        }
    }

    private static void FieldTypesInto(object? v, string path, Type declared, int depth, List<string> rows, HashSet<object> seen, System.Reflection.Assembly asm)
    {
        if (rows.Count > 3000) return;
        var actual = v?.GetType();
        string Short(object? x)
        {
            if (x == null) return "null";
            if (x is System.Collections.ICollection c) return $"{x.GetType().Name}[{c.Count}]";
            var s = x.ToString() ?? "";
            return s.Length > 60 ? s.Substring(0, 60) + "..." : s;
        }
        rows.Add($"{path} : {declared.Name}{(actual != null && actual != declared ? " (" + actual.Name + ")" : "")} = {Short(v)}");
        if (v == null || depth <= 0) return;
        var t = v.GetType();
        if (t.IsPrimitive || t.IsEnum || v is string || v is decimal || v is Delegate || v is Type) return;
        if (!t.IsValueType && !seen.Add(v)) return;
        if (v is System.Collections.IEnumerable) return;
        if (t.Assembly != asm) return;
        foreach (var f in t.GetFields(InstanceFields))
        {
            object? fv;
            try { fv = f.GetValue(v); } catch { continue; }
            FieldTypesInto(fv, path + "." + f.Name, f.FieldType, depth - 1, rows, seen, asm);
        }
    }

    /// <summary>Last resort: empty every stack/queue/list held in CardSelectCmd statics.</summary>
    public static int ClearSelectorCollections()
    {
        var type = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly.GetType("MegaCrit.Sts2.Core.Commands.CardSelectCmd");
        if (type == null) return 0;
        var cleared = 0;
        foreach (var f in type.GetFields(StaticFields))
        {
            object? v;
            try { v = f.GetValue(null); } catch { continue; }
            if (v == null || v is string) continue;
            var clear = v.GetType().GetMethod("Clear", Type.EmptyTypes);
            if (clear == null || !(v is System.Collections.IEnumerable)) continue;
            try { clear.Invoke(v, null); cleared++; Err($"[FAST] cleared {type.Name}::{f.Name}"); } catch { }
        }
        return cleared;
    }

    /// <summary>What the game's card-selector command holds (for diagnosing leaks).</summary>
    public static Dictionary<string, string> ProbeSelector()
    {
        var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
        var result = new Dictionary<string, string>();
        foreach (var name in new[] { "MegaCrit.Sts2.Core.Commands.CardSelectCmd" })
        {
            var type = asm.GetType(name);
            if (type == null) { result[name] = "not found"; continue; }
            foreach (var f in type.GetFields(StaticFields | System.Reflection.BindingFlags.Instance))
            {
                object? v = null;
                try { v = f.IsStatic ? f.GetValue(null) : null; } catch { }
                result[$"{name}::{f.Name}:{f.FieldType.Name}{(f.IsInitOnly ? " readonly" : "")}"] =
                    Describe(v, 3, new HashSet<object>(ReferenceEqualityComparer.Instance));
            }
            foreach (var n in type.GetNestedTypes(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic))
                result[$"{name}+{n.Name}"] = "nested type";
        }
        return result;
    }

    /// <summary>Replacement for task.Wait(2000) after a background game task: wait until it
    /// finishes or asks for a selection, pumping the inline context (cap 2 s x Patience).</summary>
    public static void Settle(Task task, Func<bool> prompted, Action pump)
    {
        var sw = Stopwatch.StartNew();
        var cap = SettleOn ? 2000L * Patience : 2000L;
        while (!task.IsCompleted && !prompted() && sw.ElapsedMilliseconds < cap)
        {
            pump();
            if (task.IsCompleted || prompted()) break;
            Thread.Sleep(1);
        }
    }

    /// <summary>Replacement for Thread.Sleep inside RunSimulator.</summary>
    public static void Nap(int ms)
    {
        if (ms >= 50 && SleepScale != 1.0)
        {
            var scaled = (int)Math.Round(ms * SleepScale);
            if (scaled <= 0) { Thread.Yield(); return; }
            Thread.Sleep(scaled);
            return;
        }
        Thread.Sleep(ms);
    }

    /// <summary>Replacement for Console.Error.WriteLine inside RunSimulator.</summary>
    public static void Err(string message)
    {
        if (!Quiet) Console.Error.WriteLine(message);
    }

    public static void Err(object? message)
    {
        if (!Quiet) Console.Error.WriteLine(message);
    }

    private static void Fresh(ref RunSimulator sim)
    {
        try { _previousSelector = SelectorOf(sim); } catch { _previousSelector = null; }
        try { sim.CleanUp(); } catch { /* the next run starts clean anyway */ }
        if (_targeted != null) foreach (var action in _targeted) action();
        if (StaticRestore && _snapshot != null) RestoreStatics();
        sim = new RunSimulator();
        _resets++;
    }

    // ----- static restore: put the game's static state back to how it was before the first run -----
    // Opt-in (STS2_STATIC_RESTORE=1). Taken once, right after the game's model database is
    // initialised (first start_run / load_save), and restored before every later run:
    //  * every static field of the game assembly: value/reference put back (when not readonly);
    //  * collections reachable from them (and from game objects they point to, 2 levels deep):
    //    contents put back in place;
    //  * plain fields of game objects reachable that way (2 levels): values put back.

    public static readonly bool StaticRestore = Environment.GetEnvironmentVariable("STS2_STATIC_RESTORE") == "1";
    private static List<Action>? _snapshot;
    private static int _snapshotFields;

    // Always restored, even without STS2_STATIC_RESTORE: game state found to leak between runs in
    // one process on the the training PC (Dec 14 diagnose): the static Rng instances (Rng.Chaotic advances
    // during a game) and CardSelectCmd's active selector ("A card selector is already active").
    private static List<Action>? _targeted;
    private static readonly string[] TargetedTypes = { "MegaCrit.Sts2.Core.Random.Rng", "MegaCrit.Sts2.Core.Commands.CardSelectCmd",
        "SaveManager", "ProgressSaveManager", "CombatTurnState", "NetCombatCardDb", "CombatManager", "NetLoadingHandle" };

    private static void SnapshotTargeted()
    {
        var restore = new List<Action>();
        var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
        foreach (var name in TargetedTypes)
        {
            var type = asm.GetType(name);
            if (type == null && !name.Contains('.'))
            {
                try { type = asm.GetTypes().FirstOrDefault(t => t.Name == name && !t.IsGenericTypeDefinition); }
                catch (System.Reflection.ReflectionTypeLoadException e) { type = e.Types.FirstOrDefault(t => t != null && t.Name == name); }
            }
            if (type == null) { Err($"[FAST] targeted type not found: {name}"); continue; }
            foreach (var f in type.GetFields(StaticFields))
            {
                if (f.IsLiteral) continue;
                object? v;
                try { v = f.GetValue(null); } catch { continue; }
                if (!f.IsInitOnly)
                {
                    var field = f;
                    var value = v;
                    restore.Add(() => { try { field.SetValue(null, value); } catch { } });
                }
                Capture(v, 8, restore, seen, asm);
            }
        }
        _targeted = restore;
        Err($"[FAST] targeted snapshot: {restore.Count} restore actions");
    }

    public static void SnapshotStaticsOnce()
    {
        if (_targeted == null) SnapshotTargeted();
        if (!StaticRestore || _snapshot != null) return;
        var restore = new List<Action>();
        var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
        Type?[] types;
        try { types = asm.GetTypes(); }
        catch (System.Reflection.ReflectionTypeLoadException e) { types = e.Types; }
        foreach (var type in types)
        {
            if (type == null || type.IsGenericTypeDefinition || type.ContainsGenericParameters) continue;
            if (type.Namespace == "Sts2Headless") continue;  // never our own state
            System.Reflection.FieldInfo[] fields;
            try { fields = type.GetFields(StaticFields); } catch { continue; }
            foreach (var f in fields)
            {
                if (f.IsLiteral) continue;
                object? v;
                try { v = f.GetValue(null); } catch { continue; }
                _snapshotFields++;
                if (!f.IsInitOnly)
                {
                    var field = f;
                    var value = v;
                    restore.Add(() => { try { field.SetValue(null, value); } catch { } });
                }
                Capture(v, 2, restore, seen, asm);
            }
        }
        _snapshot = restore;
        Err($"[FAST] static snapshot: {_snapshotFields} static fields, {restore.Count} restore actions");
    }

    private static void Capture(object? v, int depth, List<Action> restore, HashSet<object> seen, System.Reflection.Assembly asm)
    {
        if (v == null) return;
        var t = v.GetType();
        if (t.IsPrimitive || t.IsEnum || v is string || v is Delegate || v is Type || v is System.Reflection.MemberInfo) return;
        if (t.IsValueType) return;
        if (!seen.Add(v)) return;
        if (t.IsGenericType && (t.GetGenericTypeDefinition() == typeof(AsyncLocal<>) || t.GetGenericTypeDefinition() == typeof(ThreadLocal<>)))
        {
            var prop = t.GetProperty("Value");
            if (prop != null && prop.CanRead && prop.CanWrite)
            {
                object? current = null;
                try { current = prop.GetValue(v); } catch { }
                restore.Add(() => { try { prop.SetValue(v, current); } catch { } });
                Capture(current, depth - 1, restore, seen, asm);
            }
            return;
        }
        if (TryCaptureCollection(v, t, restore))
        {
            if (depth > 0 && v is System.Collections.IEnumerable items)
            {
                var n = 0;
                foreach (var item in items)
                {
                    if (n++ > 5000) break;
                    if (item != null && item.GetType().Assembly == asm) Capture(item, depth - 1, restore, seen, asm);
                }
            }
            return;
        }
        if (t.Assembly != asm || depth <= 0) return;
        foreach (var f in t.GetFields(InstanceFields))
        {
            object? fv;
            try { fv = f.GetValue(v); } catch { continue; }
            if (!f.IsInitOnly)
            {
                var field = f;
                var owner = v;
                var value = fv;
                restore.Add(() => { try { field.SetValue(owner, value); } catch { } });
            }
            Capture(fv, depth - 1, restore, seen, asm);
        }
    }

    private static bool TryCaptureCollection(object v, Type t, List<Action> restore)
    {
        if (t.IsArray)
        {
            var array = (Array)v;
            if (array.Rank != 1) return true;
            var copy = (Array)array.Clone();
            restore.Add(() => { try { Array.Copy(copy, array, copy.Length); } catch { } });
            return true;
        }
        if (t.IsGenericType && (t.GetGenericTypeDefinition() == typeof(Stack<>) || t.GetGenericTypeDefinition() == typeof(Queue<>)))
        {
            var isStack = t.GetGenericTypeDefinition() == typeof(Stack<>);
            var clearM = t.GetMethod("Clear")!;
            var addM = t.GetMethod(isStack ? "Push" : "Enqueue")!;
            var saved = new List<object?>();
            try { foreach (var item in (System.Collections.IEnumerable)v) saved.Add(item); } catch { return true; }
            if (isStack) saved.Reverse();   // enumeration is top-first; push bottom-first
            restore.Add(() =>
            {
                try
                {
                    clearM.Invoke(v, null);
                    foreach (var item in saved) addM.Invoke(v, new[] { item });
                }
                catch { }
            });
            return true;
        }
        var iface = t.GetInterfaces().FirstOrDefault(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(ICollection<>));
        if (iface == null) return false;
        var isReadOnly = iface.GetProperty("IsReadOnly");
        try { if (isReadOnly != null && (bool)isReadOnly.GetValue(v)!) return true; } catch { return true; }
        var clear = iface.GetMethod("Clear");
        var add = iface.GetMethod("Add");
        if (clear == null || add == null || v is not System.Collections.IEnumerable e) return true;
        var items = new List<object?>();
        try { foreach (var item in e) items.Add(item); } catch { return true; }
        restore.Add(() =>
        {
            try
            {
                clear.Invoke(v, null);
                foreach (var item in items) add.Invoke(v, new[] { item });
            }
            catch { }
        });
        return true;
    }

    public static void RestoreStatics()
    {
        if (_snapshot == null) return;
        foreach (var action in _snapshot) action();
    }

    // ----- diagnostics: which static state of the game changes during a run -----

    private const System.Reflection.BindingFlags StaticFields =
        System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public |
        System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;

    private const System.Reflection.BindingFlags InstanceFields =
        System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public |
        System.Reflection.BindingFlags.NonPublic;

    public static Dictionary<string, string> StaticDigest()
    {
        var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
        Type?[] types;
        try { types = asm.GetTypes(); }
        catch (System.Reflection.ReflectionTypeLoadException e) { types = e.Types; }
        var result = new Dictionary<string, string>();
        foreach (var type in types)
        {
            if (type == null || type.IsGenericTypeDefinition || type.ContainsGenericParameters) continue;
            if (type.Namespace == "Sts2Headless") continue;  // never our own state
            System.Reflection.FieldInfo[] fields;
            try { fields = type.GetFields(StaticFields); } catch { continue; }
            foreach (var f in fields)
            {
                if (f.IsLiteral) continue;
                object? v;
                try { v = f.GetValue(null); } catch { continue; }
                try { result[$"{type.FullName}::{f.Name}"] = Describe(v, 2, new HashSet<object>(ReferenceEqualityComparer.Instance)); }
                catch (Exception ex) { result[$"{type.FullName}::{f.Name}"] = "!" + ex.GetType().Name; }
            }
        }
        return result;
    }

    private static string Short(string text) =>
        text.Length <= 80 ? text : Convert.ToHexString(SHA1.HashData(Encoding.UTF8.GetBytes(text)), 0, 6) + $"#{text.Length}";

    private static string Describe(object? v, int depth, HashSet<object> seen)
    {
        if (v == null) return "null";
        var t = v.GetType();
        if (t.IsPrimitive || t.IsEnum || v is string || v is decimal) return v.ToString() ?? "";
        if (v is Delegate d) return $"delegate x{d.GetInvocationList().Length}";
        if (!t.IsValueType && !seen.Add(v)) return "<seen>";
        if (v is System.Collections.IEnumerable e && v is System.Collections.ICollection col)
        {
            if (depth <= 0) return $"{t.Name}[{col.Count}]";
            var parts = new List<string>();
            var n = 0;
            foreach (var item in e)
            {
                if (n++ >= 200) break;
                parts.Add(Describe(item, depth - 1, seen));
            }
            return $"{t.Name}[{col.Count}]:" + Short(string.Join(",", parts));
        }
        if (depth <= 0) return t.Name;
        var fieldParts = new List<string>();
        foreach (var f in t.GetFields(InstanceFields).Take(40))
        {
            object? fv;
            try { fv = f.GetValue(v); } catch { continue; }
            fieldParts.Add(f.Name + "=" + Describe(fv, depth - 1, seen));
        }
        return t.Name + "{" + Short(string.Join(";", fieldParts)) + "}";
    }

    public static string Hash(Dictionary<string, object?>? state)
    {
        var json = JsonSerializer.Serialize(state, HashOpts);
        var bytes = SHA1.HashData(Encoding.UTF8.GetBytes(json));
        return Convert.ToHexString(bytes, 0, 8).ToLowerInvariant();
    }

    public static Dictionary<string, object?>? Dispatch(
        ref RunSimulator sim, JsonElement cmd, Func<RunSimulator, JsonElement, Dictionary<string, object?>?> handle)
    {
        var type = cmd.TryGetProperty("cmd", out var c) ? c.GetString() ?? "" : "";
        switch (type)
        {
            case "ping":
                return new Dictionary<string, object?>
                {
                    ["type"] = "pong",
                    ["id"] = cmd.TryGetProperty("id", out var id) ? id.ToString() : null,
                };

            case "fast_info":
            {
                using var proc = Process.GetCurrentProcess();
                return new Dictionary<string, object?>
                {
                    ["type"] = "fast_info",
                    ["version"] = "fastsim-1",
                    ["pid"] = Environment.ProcessId,
                    ["runs"] = _runs,
                    ["resets"] = _resets,
                    ["stale_selector_purges"] = PurgedStale,
                    ["snapshots"] = Snapshots.Count,
                    ["uptime_sec"] = Math.Round(Uptime.Elapsed.TotalSeconds, 2),
                    ["working_set_mb"] = proc.WorkingSet64 / (1024 * 1024),
                    ["gc_heap_mb"] = GC.GetTotalMemory(false) / (1024 * 1024),
                    ["gc_counts"] = new[] { GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2) },
                    ["sleep_scale"] = SleepScale,
                    ["quiet"] = Quiet,
                };
            }

            case "runstate_digest":
            {
                var depth = cmd.TryGetProperty("depth", out var dEl) && dEl.TryGetInt32(out var dv) ? dv : 5;
                var rs = typeof(RunSimulator).GetField("_runState", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)?.GetValue(sim);
                return new Dictionary<string, object?> { ["type"] = "runstate_digest", ["fields"] = Flatten(rs, depth) };
            }

            case "probe_selector":
                return new Dictionary<string, object?> { ["type"] = "probe", ["fields"] = ProbeSelector() };

            case "static_digest":
                return new Dictionary<string, object?> { ["type"] = "static_digest", ["fields"] = StaticDigest() };

            case "field_types":
            {
                // {"cmd":"field_types","type":"MegaCrit...SaveManager","field":"_instance","depth":3}
                // Instance-field names and declared types (plus a short value) below one static field.
                var typeName = cmd.TryGetProperty("type", out var tEl) ? tEl.GetString() : null;
                var fieldName = cmd.TryGetProperty("field", out var fEl) ? fEl.GetString() : null;
                var depth = cmd.TryGetProperty("depth", out var dEl2) && dEl2.TryGetInt32(out var dv2) ? dv2 : 3;
                var asm = typeof(MegaCrit.Sts2.Core.Runs.RunManager).Assembly;
                var targetType = typeName == null ? null : asm.GetType(typeName);
                if (targetType == null)
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"targetType not found: {typeName}" };
                var field = fieldName == null ? null : targetType.GetField(fieldName, StaticFields);
                if (field == null)
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"static field not found: {fieldName}" };
                var rows = new List<string>();
                FieldTypesInto(field.GetValue(null), $"{targetType.Name}::{fieldName}", field.FieldType, depth, rows,
                               new HashSet<object>(ReferenceEqualityComparer.Instance), asm);
                return new Dictionary<string, object?> { ["type"] = "field_types", ["rows"] = rows };
            }

            case "reset":
                Fresh(ref sim);
                Active = sim;
                _used = false;
                return new Dictionary<string, object?> { ["type"] = "ok" };

            case "forget":
            {
                if (cmd.TryGetProperty("path", out var p) && p.GetString() is { } key)
                    Snapshots.TryRemove(key, out _);
                else
                    Snapshots.Clear();
                return new Dictionary<string, object?> { ["type"] = "ok" };
            }

            case "start_run":
            case "load_save":
            {
                if (_used) Fresh(ref sim);
                _used = true;
                Active = sim;
                _runs++;
                var response = handle(sim, cmd);
                if (response != null && response.TryGetValue("message", out var msg)
                    && msg is string text && text.Contains("card selector is already active") && _previousSelector != null)
                {
                    var n = Purge(_previousSelector) + ClearSelectorCollections();
                    Err($"[FAST] stale card selector: purged {n} reference(s), retrying once");
                    PurgedStale++;
                    try { sim.CleanUp(); } catch { }
                    sim = new RunSimulator();
                    Active = sim;
                    response = handle(sim, cmd);
                }
                return response;
            }

            case "batch":
            {
                if (!cmd.TryGetProperty("requests", out var list) || list.ValueKind != JsonValueKind.Array)
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = "batch needs 'requests'" };
                var wantHashes = cmd.TryGetProperty("hashes", out var h) && h.ValueKind == JsonValueKind.True;
                var hashes = wantHashes ? new List<string>() : null;
                Dictionary<string, object?>? last = null;
                var steps = 0;
                foreach (var request in list.EnumerateArray())
                {
                    try { last = Dispatch(ref sim, request, handle); }
                    catch (Exception ex)
                    {
                        last = new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"{ex.GetType().Name}: {ex.Message}" };
                    }
                    steps++;
                    hashes?.Add(Hash(last));
                    if (last != null && last.TryGetValue("type", out var t) && t as string == "error")
                        break;
                }
                var result = last != null ? new Dictionary<string, object?>(last) : new Dictionary<string, object?>();
                result["batch_steps"] = steps;
                if (hashes != null) result["batch_hashes"] = hashes;
                return result;
            }

            default:
                return handle(sim, cmd);
        }
    }
}
