// Phase-one modeless STEM DAQ control palette for GMS 3.
//
// The palette never opens a network socket. Button callbacks copy typed values
// to persistent tags and increment Request:Sequence. stem_dm_viewer.py consumes
// the request between image polls and writes current state back to the tags.

string STEMRoot() { return "STEM DAQ"; }

string STEMReadString(string path, string fallback)
{
    string value;
    if (GetPersistentTagGroup().TagGroupGetTagAsString(path, value))
        return value;
    return fallback;
}

number STEMReadNumber(string path, number fallback)
{
    number value;
    if (GetPersistentTagGroup().TagGroupGetTagAsNumber(path, value))
        return value;
    return fallback;
}

number STEMReadBoolean(string path, number fallback)
{
    number value;
    if (GetPersistentTagGroup().TagGroupGetTagAsBoolean(path, value))
        return value;
    return fallback;
}

number STEMStageIndex(string stage)
{
    if (stage == "raw") return 0;
    if (stage == "dark_subtracted") return 1;
    if (stage == "dark_blr") return 2;
    if (stage == "corrected") return 3;
    if (stage == "thresholded") return 4;
    return 3;
}

string STEMStageName(number index)
{
    if (index == 0) return "raw";
    if (index == 1) return "dark_subtracted";
    if (index == 2) return "dark_blr";
    if (index == 3) return "corrected";
    if (index == 4) return "thresholded";
    return "corrected";
}

taggroup STEMStageChoice(string identifier, string initialStage)
{
    taggroup entries;
    taggroup choice = DLGCreateChoice(entries, STEMStageIndex(initialStage)).DLGIdentifier(identifier);
    choice.DLGAddChoiceItemEntry("raw");
    choice.DLGAddChoiceItemEntry("dark_subtracted");
    choice.DLGAddChoiceItemEntry("dark_blr");
    choice.DLGAddChoiceItemEntry("corrected");
    choice.DLGAddChoiceItemEntry("thresholded");
    return choice;
}

taggroup STEMLabeledField(string label, taggroup field)
{
    return DLGGroupItems(DLGCreateLabel(label, 24), field);
}

class STEMDAQControlPalette : UIFrame
{
    number tickTask;          // periodic main-thread task: refreshes the read-only status fields every 0.5 s
    number modeWaitSequence;  // request sequence of a queued mode_preview whose reply the tick is waiting for (0 = none)
    number modeWaitTicks;
    number newestWaiting;     // "Fill in newest" queued: copy the reply into the archived-dark field once
    number newestWaitSequence;
    number newestWaitTicks;

    void RequestViewerStop(object self)
    {
        GetPersistentTagGroup().TagGroupSetTagAsBoolean(STEMRoot() + ":Viewer:StopRequested", 1);
    }

    void StopTick(object self)
    {
        if (tickTask != 0) RemoveMainThreadTask(tickTask);
        tickTask = 0;
    }

    ~STEMDAQControlPalette(object self)
    {
        self.StopTick();
        self.RequestViewerStop();
    }

    // DM calls this when the palette window is closed (X): stop the timer at once, so no tick runs on a closed window
    // ("Attempt to dispatch method of a null tag group"), and stop the viewer.
    void AboutToCloseDocument(object self, number verify)
    {
        self.StopTick();
        self.RequestViewerStop();
    }

    // Safety net for the timer: once the window is gone its fields are gone; then stop quietly instead of failing.
    number PaletteIsOpen(object self)
    {
        taggroup field = self.LookupElement("status-engine");
        return field.TagGroupIsValid();
    }

    void QueueCommand(object self, string command)
    {
        taggroup tags = GetPersistentTagGroup();
        number sequence = 0;
        tags.TagGroupGetTagAsLong(STEMRoot() + ":Control:Request:Sequence", sequence);
        tags.TagGroupSetTagAsString(STEMRoot() + ":Control:Request:Command", command);
        // Sequence is committed last so Python cannot observe partial fields.
        tags.TagGroupSetTagAsLong(STEMRoot() + ":Control:Request:Sequence", sequence + 1);
        self.DLGValue("status-message", "Queued: " + command);
    }

    void RefreshStatus(object self)
    {
        string base = STEMRoot() + ":State:";
        number online = STEMReadBoolean(base + "EngineOnline", 0);
        string engineStatus = "offline";
        if (online) engineStatus = "online";
        self.DLGValue("status-engine", engineStatus);
        self.DLGValue("status-control", STEMReadString(base + "Control", "waiting"));
        self.DLGValue("status-acquisition", STEMReadString(base + "Acquisition", "unknown"));
        self.DLGValue("status-visualization", STEMReadString(base + "Visualization", "unknown"));
        self.DLGValue("status-burst", STEMReadString(base + "Burst", "unknown"));
        self.DLGValue("status-instrument", STEMReadString(base + "Instrument", "unknown"));
        self.DLGValue("status-message", STEMReadString(base + "Message", ""));
        string ops = STEMRoot() + ":State:Ops:";
        string opsWrite = "READ-ONLY sidecar";
        if (STEMReadBoolean(ops + "WriteAllowed", 0)) opsWrite = "writes enabled";
        self.DLGValue("ops-write", opsWrite);
        self.DLGValue("ops-receivers", STEMReadString(ops + "Receivers", "no ops sidecar reply yet"));
        self.DLGValue("ops-op-name", STEMReadString(ops + "OperationName", ""));
        self.DLGValue("ops-op-state", STEMReadString(ops + "OperationState", "idle"));
        self.DLGValue("ops-op-step", STEMReadString(ops + "OperationStep", ""));
        self.DLGValue("ops-op-error", STEMReadString(ops + "OperationError", ""));
        self.DLGValue("ops-plan", STEMReadString(ops + "Plan", ""));
        self.DLGValue("ops-message", STEMReadString(ops + "Message", ""));
        // read-only, so refreshed every tick (the editable camera fields stay in ReloadSettings)
        self.DLGValue("gain-status", STEMReadString(STEMRoot() + ":Control:Camera:ZlpGainText", "ZLP gain: not reported yet"));
        self.DLGValue("gain-message", STEMReadString(STEMRoot() + ":Control:Camera:ZlpGainMessage", ""));
    }

    void ReloadSettings(object self)
    {
        string visual = STEMRoot() + ":Control:Visualization:";
        string burst = STEMRoot() + ":Control:Burst:";
        string camera = STEMRoot() + ":Control:Camera:";
        string scan = STEMRoot() + ":Control:Scan:";
        string cameraService = "offline";
        if (STEMReadBoolean(camera + "ServiceOnline", 0)) cameraService = "online";
        self.DLGValue("viz-publishing", STEMReadBoolean(visual + "Publishing", 1));
        self.DLGValue("viz-stage", STEMStageIndex(STEMReadString(visual + "ProcessingStage", "corrected")));
        self.DLGValue("viz-rate", STEMReadNumber(visual + "RefreshHz", 1.0));
        self.DLGValue("viz-representative", STEMReadNumber(visual + "RepresentativeFrame", 64));
        self.DLGValue("viz-include-representative", STEMReadBoolean(visual + "IncludeRepresentative", 1));
        self.DLGValue("viz-include-sum", STEMReadBoolean(visual + "IncludeSum", 1));
        self.DLGValue("viz-include-cumulative", STEMReadBoolean(visual + "IncludeCumulative", 1));
        self.DLGValue("viz-zlp", STEMReadNumber(visual + "ZLPThreshold", 0));
        self.DLGValue("viz-core", STEMReadNumber(visual + "CoreLossThreshold", 0));

        self.DLGValue("burst-stage", STEMStageIndex(STEMReadString(burst + "ProcessingStage", "corrected")));
        self.DLGValue("burst-file", STEMReadString(burst + "FilepathTemplate", "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5"));
        self.DLGValue("burst-dataset", STEMReadString(burst + "DatasetName", "/frames"));
        self.DLGValue("burst-buckets", STEMReadNumber(burst + "BucketsPerCapture", 1));
        self.DLGValue("burst-count", STEMReadNumber(burst + "CaptureCount", 1));
        self.DLGValue("burst-rearm", STEMReadBoolean(burst + "RearmAfterWrite", 1));
        self.DLGValue("burst-strict", STEMReadBoolean(burst + "StrictComplete", 0));
        self.DLGValue("burst-zlp", STEMReadNumber(burst + "ZLPThreshold", 0));
        self.DLGValue("burst-core", STEMReadNumber(burst + "CoreLossThreshold", 0));

        self.DLGValue("camera-service", cameraService);
        self.DLGValue("camera-mode", STEMReadString(camera + "Mode", "unknown"));
        self.DLGValue("camera-power", STEMReadString(camera + "PowerState", "unknown"));
        self.DLGValue("camera-insertion", STEMReadString(camera + "InsertionState", "unknown"));
        self.DLGValue("camera-temperature", STEMReadString(camera + "MaximumTemperature", "unknown"));
        self.DLGValue("camera-target", STEMReadString(camera + "TargetTemperatureText", "unknown"));
        self.DLGValue("detector-links", STEMReadString(camera + "DetectorLinks", "unknown"));
        self.DLGValue("detector-sync", STEMReadString(camera + "SynchronizationText", "unknown"));
        self.DLGValue("detector-aligned", STEMReadString(camera + "AlignmentText", "unknown"));
        self.DLGValue("gain-status", STEMReadString(camera + "ZlpGainText", "ZLP gain: not reported yet"));
        self.DLGValue("operation-name", STEMReadString(camera + "OperationName", ""));
        self.DLGValue("operation-state", STEMReadString(camera + "OperationState", "idle"));
        self.DLGValue("operation-step", STEMReadString(camera + "OperationStep", ""));
        self.DLGValue("operation-completed", STEMReadNumber(camera + "OperationCompletedSteps", 0));
        self.DLGValue("operation-total", STEMReadNumber(camera + "OperationTotalSteps", 0));
        self.DLGValue("operation-error", STEMReadString(camera + "OperationError", ""));
        self.DLGValue("temperature-read-status", STEMReadString(camera + "TemperatureReadStatus", "not read"));
        self.DLGValue("temperature-warning", STEMReadString(camera + "TemperatureWarning", ""));
        self.DLGValue("bias-read-status", STEMReadString(camera + "BiasReadStatus", "not read"));
        self.DLGValue("link-read-status", STEMReadString(camera + "LinkReadStatus", "not read"));
        self.DLGValue("temp-Q1", STEMReadString(camera + "Temperature:Q1", "not read"));
        self.DLGValue("temp-Q2", STEMReadString(camera + "Temperature:Q2", "not read"));
        self.DLGValue("temp-Q3", STEMReadString(camera + "Temperature:Q3", "not read"));
        self.DLGValue("temp-Q4", STEMReadString(camera + "Temperature:Q4", "not read"));
        self.DLGValue("temp-B1", STEMReadString(camera + "Temperature:B1", "not read"));
        self.DLGValue("temp-B2", STEMReadString(camera + "Temperature:B2", "not read"));
        self.DLGValue("temp-HS1", STEMReadString(camera + "Temperature:HS1", "not read"));
        self.DLGValue("temp-HS2", STEMReadString(camera + "Temperature:HS2", "not read"));
        self.DLGValue("bias-DVDD18", STEMReadString(camera + "Bias:DVDD18", "not read"));
        self.DLGValue("bias-DVDD33", STEMReadString(camera + "Bias:DVDD33", "not read"));
        self.DLGValue("bias-DVDD2", STEMReadString(camera + "Bias:DVDD2", "not read"));
        self.DLGValue("bias-LVDSBIAS", STEMReadString(camera + "Bias:LVDSBIAS", "not read"));
        self.DLGValue("bias-AVDD", STEMReadString(camera + "Bias:AVDD", "not read"));
        self.DLGValue("bias-VDDP", STEMReadString(camera + "Bias:VDDP", "not read"));
        self.DLGValue("bias-VDDR", STEMReadString(camera + "Bias:VDDR", "not read"));
        self.DLGValue("bias-VGUARD", STEMReadString(camera + "Bias:VGUARD", "not read"));
        self.DLGValue("bias-BIASN", STEMReadString(camera + "Bias:BIASN", "not read"));
        self.DLGValue("bias-BIASP", STEMReadString(camera + "Bias:BIASP", "not read"));
        self.DLGValue("bias-N3BUF", STEMReadString(camera + "Bias:N3BUF", "not read"));
        self.DLGValue("bias-OSBUF", STEMReadString(camera + "Bias:OSBUF", "not read"));
        self.DLGValue("bias-LVDSB_SUM", STEMReadString(camera + "Bias:LVDSB_SUM", "not read"));
        self.DLGValue("bias-3V3DIG", STEMReadString(camera + "Bias:3V3DIG", "not read"));
        self.DLGValue("bias-3V3_ANA", STEMReadString(camera + "Bias:3V3_ANA", "not read"));
        self.DLGValue("bias-3V3_EPR", STEMReadString(camera + "Bias:3V3_EPR", "not read"));
        self.DLGValue("bias-4V3", STEMReadString(camera + "Bias:4V3", "not read"));
        self.DLGValue("bias-2V8", STEMReadString(camera + "Bias:2V8", "not read"));
        self.DLGValue("bias-2V0", STEMReadString(camera + "Bias:2V0", "not read"));
        self.DLGValue("bias-M2V5", STEMReadString(camera + "Bias:M2V5", "not read"));
        self.DLGValue("bias-BIASN_SUM", STEMReadString(camera + "Bias:BIASN_SUM", "not read"));
        self.DLGValue("bias-BIASP_SUM", STEMReadString(camera + "Bias:BIASP_SUM", "not read"));
        self.DLGValue("bias-N3BUF_SUM", STEMReadString(camera + "Bias:N3BUF_SUM", "not read"));
        self.DLGValue("bias-OSBUF_SUM", STEMReadString(camera + "Bias:OSBUF_SUM", "not read"));
        self.DLGValue("link-0", STEMReadString(camera + "Link:0", "not read"));
        self.DLGValue("link-1", STEMReadString(camera + "Link:1", "not read"));
        self.DLGValue("link-2", STEMReadString(camera + "Link:2", "not read"));
        self.DLGValue("link-3", STEMReadString(camera + "Link:3", "not read"));
        self.DLGValue("link-4", STEMReadString(camera + "Link:4", "not read"));
        self.DLGValue("link-5", STEMReadString(camera + "Link:5", "not read"));
        self.DLGValue("link-6", STEMReadString(camera + "Link:6", "not read"));
        self.DLGValue("link-7", STEMReadString(camera + "Link:7", "not read"));

        self.DLGValue("scan-state", STEMReadString(scan + "State", "idle"));
        self.DLGValue("scan-number", STEMReadNumber(scan + "ScanNumber", 0));
        self.DLGValue("scan-expected", STEMReadNumber(scan + "ExpectedFrames", 0));
        self.DLGValue("scan-received", STEMReadNumber(scan + "ReceivedFrames", 0));
        self.DLGValue("scan-pause", STEMReadNumber(scan + "PauseCount", 200));
        self.DLGValue("scan-read", STEMReadNumber(scan + "ReadCount", 1));
        self.DLGValue("scan-x", STEMReadNumber(scan + "PositionsX", 1));
        self.DLGValue("scan-rows", STEMReadNumber(scan + "Rows", 1));
        self.DLGValue("scan-flyback", STEMReadNumber(scan + "Flyback", 100));
        self.DLGValue("scan-flush", STEMReadBoolean(scan + "FlushMemory", 1));
        self.RefreshStatus();
    }

    void OnStart(object self) { self.QueueCommand("start_acquisition"); }
    void OnStop(object self) { self.QueueCommand("stop_acquisition"); }
    void OnRefresh(object self) { self.ReloadSettings(); }
    void OnStopViewer(object self) { self.StopTick(); self.RequestViewerStop(); self.Close(); }

    void RefreshMode(object self)
    {
        string st = STEMRoot() + ":State:Mode:";
        self.DLGValue("mode-current", STEMReadString(st + "Current", "state not read yet"));
        self.DLGValue("mode-badge0", STEMReadString(st + "Badge0", ""));
        self.DLGValue("mode-badge1", STEMReadString(st + "Badge1", ""));
        self.DLGValue("mode-badge2", STEMReadString(st + "Badge2", ""));
        self.DLGValue("mode-badge3", STEMReadString(st + "Badge3", ""));
        self.DLGValue("mode-badge4", STEMReadString(st + "Badge4", ""));
        self.DLGValue("mode-badge5", STEMReadString(st + "Badge5", ""));
        self.DLGValue("mode-badge6", STEMReadString(st + "Badge6", ""));
        self.DLGValue("mode-badge7", STEMReadString(st + "Badge7", ""));
        self.DLGValue("mode-message", STEMReadString(st + "Message", ""));
        number index = self.LookupElement("mode-choice").DLGGetValue();
        self.DLGValue("mode-desc", STEMReadString(STEMRoot() + ":Control:Mode:Desc" + index, ""));
    }

    // "Switch mode...": ask the viewer for the exact changes; OnTick shows them for confirmation when the reply arrives.
    void OnModeSwitch(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        tags.TagGroupSetTagAsLong(STEMRoot() + ":Control:Mode:Index", self.LookupElement("mode-choice").DLGGetValue());
        self.QueueCommand("mode_preview");
        number sequence = 0;
        tags.TagGroupGetTagAsLong(STEMRoot() + ":Control:Request:Sequence", sequence);
        modeWaitSequence = sequence;
        modeWaitTicks = 0;
        self.DLGValue("mode-message", "Reading the receiver state...");
    }

    void RefreshDark(object self)
    {
        string dark = STEMRoot() + ":State:Dark:";
        string ops = STEMRoot() + ":State:Ops:";
        self.DLGValue("dark-path", STEMReadString(dark + "Path", "state not read yet"));
        self.DLGValue("dark-subtracting", STEMReadString(dark + "Subtracting", ""));
        self.DLGValue("dark-loaded-at", STEMReadString(dark + "LoadedAt", ""));
        self.DLGValue("dark-rx-warning", STEMReadString(dark + "ReceiverWarning", ""));
        self.DLGValue("dark-mismatch", STEMReadString(ops + "DarkMismatch", "unknown (no ops sidecar reply yet)"));
        string opName = STEMReadString(ops + "OperationName", "");
        string opState = "";
        string opStep = "";
        if (opName == "take_dark" || opName == "load_dark")
        {
            opState = opName + ": " + STEMReadString(ops + "OperationState", "");
            opStep = STEMReadString(ops + "OperationStep", "");
            string opError = STEMReadString(ops + "OperationError", "");
            if (opError != "") opStep = opError;
        }
        self.DLGValue("dark-op-state", opState);
        self.DLGValue("dark-op-step", opStep);
        self.DLGValue("dark-result", STEMReadString(ops + "DarkResultSummary", ""));
        if (newestWaiting)
        {
            if (STEMReadNumber(ops + "NewestDarkSequence", 0) > newestWaitSequence)
            {
                newestWaiting = 0;
                self.DLGValue("dark-archived", STEMReadString(ops + "NewestDark", ""));
            }
            else
            {
                newestWaitTicks = newestWaitTicks + 1;
                if (newestWaitTicks > 20) newestWaiting = 0;
            }
        }
    }

    void RefreshBurst(object self)
    {
        string ops = STEMRoot() + ":State:Ops:";
        self.DLGValue("burst-next", STEMReadString(STEMRoot() + ":State:BurstCounter:NextNumber", "state not read yet"));
        self.DLGValue("set-result", STEMReadString(ops + "CaptureSetResult", ""));
        self.DLGValue("set-message", STEMReadString(ops + "Message", ""));
    }

    // "Run capture set...": N bursts per stage on the first receiver, done by the ops sidecar (same code as the Qt GUI).
    // Anything that would refuse (no float mode, burst armed, not running) is checked by the sidecar
    // before a burst is taken; the reason then appears in the Message line.
    void OnCaptureSet(object self)
    {
        string spec = self.LookupElement("set-spec").DLGGetStringValue();
        GetPersistentTagGroup().TagGroupSetTagAsString(STEMRoot() + ":Control:Ops:CaptureSpec", spec);
        string text = "Take these bursts (stage:count): " + spec + "\n\nDark subtraction and BLR are switched on where a stage needs them and STAY ON afterwards; the burst writer is left disarmed.\n\nA manifest (burst numbers per stage, flags, dark, sensor map, tiles) is saved beside the sidecar (dm_ext\\capture_sets) and in <burst folder>/capture_sets on the receiver host.\n\nContinue?";
        if (!OKCancelDialog(text))
            return;
        self.DLGValue("set-result", "");
        self.QueueCommand("ops_capture_set");
    }

    void OnTakeDark(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:Ops:";
        tags.TagGroupSetTagAsString(root + "DarkNote", self.LookupElement("dark-note").DLGGetStringValue());
        tags.TagGroupSetTagAsBoolean(root + "DarkKeepRaw", self.LookupElement("dark-keep-raw").DLGGetValue());
        string text = "Is the camera dark (no beam)?\n\nA dark is only valid while the FPGA boards are not restarted, resynced or re-aligned between the dark and the data.";
        if (!OKCancelDialog(text + "\n\nTake the dark now? (about 1-5 minutes; loading it is a separate step)"))
            return;
        self.QueueCommand("ops_take_dark");
    }

    void OnLoadNewDark(object self)
    {
        string ops = STEMRoot() + ":State:Ops:";
        if (STEMReadString(ops + "DarkResultName", "") == "")
        {
            OKDialog("No new dark yet: press 'Take dark...' and wait until the result line shows the archived dark.");
            return;
        }
        if (!OKCancelDialog(STEMReadString(ops + "DarkLoadText", "Load the new dark?")))
            return;
        self.QueueCommand("ops_load_new_dark");
    }

    void OnDarkNewest(object self)
    {
        newestWaitSequence = STEMReadNumber(STEMRoot() + ":State:Ops:NewestDarkSequence", 0);
        newestWaiting = 1;
        newestWaitTicks = 0;
        self.QueueCommand("ops_latest_dark");
    }

    void OnLoadArchivedDark(object self)
    {
        string name = self.LookupElement("dark-archived").DLGGetStringValue();
        GetPersistentTagGroup().TagGroupSetTagAsString(STEMRoot() + ":Control:Ops:ArchivedDark", name);
        if (name == "")
        {
            OKDialog("Type an archived dark name (dark_<stamp>.h5) or press 'Fill in newest' first.");
            return;
        }
        if (!OKCancelDialog(name + "\n\n" + STEMReadString(STEMRoot() + ":State:Ops:ArchivedLoadText", "Load this archived dark on every receiver?")))
            return;
        self.QueueCommand("ops_load_archived_dark");
    }

    void OnTick(object self)
    {
        if (tickTask == 0) return;
        if (!self.PaletteIsOpen())
        {
            self.StopTick();
            self.RequestViewerStop();
            return;
        }
        self.RefreshStatus();
        self.RefreshMode();
        self.RefreshDark();
        self.RefreshBurst();
        if (modeWaitSequence <= 0) return;
        string st = STEMRoot() + ":State:Mode:";
        if (STEMReadNumber(st + "PlanSequence", 0) != modeWaitSequence)
        {
            modeWaitTicks = modeWaitTicks + 1;
            if (modeWaitTicks > 20)
            {
                modeWaitSequence = 0;
                self.DLGValue("mode-message", "No reply from the DM viewer within 10 s (is stem_dm_viewer.py running?)");
            }
            return;
        }
        modeWaitSequence = 0;  // cleared before the modal dialog so a re-entrant tick does not show it twice
        string text = STEMReadString(st + "PlanText", "");
        if (STEMReadBoolean(st + "PlanOK", 0))
        {
            if (OKCancelDialog(text + "\n\nSwitch now?"))
                self.QueueCommand("mode_apply");
            else
                GetPersistentTagGroup().TagGroupSetTagAsString(st + "Message", "Switch cancelled; nothing was sent.");
        }
        else
            OKDialog(text);
    }

    void StoreVisualization(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:Visualization:";
        tags.TagGroupSetTagAsBoolean(root + "Publishing", self.LookupElement("viz-publishing").DLGGetValue());
        tags.TagGroupSetTagAsString(root + "ProcessingStage", STEMStageName(self.LookupElement("viz-stage").DLGGetValue()));
        tags.TagGroupSetTagAsNumber(root + "RefreshHz", self.LookupElement("viz-rate").DLGGetValue());
        tags.TagGroupSetTagAsLong(root + "RepresentativeFrame", self.LookupElement("viz-representative").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "IncludeRepresentative", self.LookupElement("viz-include-representative").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "IncludeSum", self.LookupElement("viz-include-sum").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "IncludeCumulative", self.LookupElement("viz-include-cumulative").DLGGetValue());
        tags.TagGroupSetTagAsNumber(root + "ZLPThreshold", self.LookupElement("viz-zlp").DLGGetValue());
        tags.TagGroupSetTagAsNumber(root + "CoreLossThreshold", self.LookupElement("viz-core").DLGGetValue());
    }

    void OnApplyVisualization(object self)
    {
        self.StoreVisualization();
        self.QueueCommand("apply_visualization");
    }

    void OnRestartAccumulation(object self)
    {
        if (!OKCancelDialog("Start a new cumulative sum on the receiver? The current cumulative image is discarded (no receiver restart; save it first with File > Save if needed)."))
            return;
        self.QueueCommand("restart_accumulation");
    }

    void StoreBurst(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:Burst:";
        tags.TagGroupSetTagAsString(root + "ProcessingStage", STEMStageName(self.LookupElement("burst-stage").DLGGetValue()));
        tags.TagGroupSetTagAsString(root + "FilepathTemplate", self.LookupElement("burst-file").DLGGetStringValue());
        tags.TagGroupSetTagAsString(root + "DatasetName", self.LookupElement("burst-dataset").DLGGetStringValue());
        tags.TagGroupSetTagAsLong(root + "BucketsPerCapture", self.LookupElement("burst-buckets").DLGGetValue());
        tags.TagGroupSetTagAsLong(root + "CaptureCount", self.LookupElement("burst-count").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "RearmAfterWrite", self.LookupElement("burst-rearm").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "StrictComplete", self.LookupElement("burst-strict").DLGGetValue());
        tags.TagGroupSetTagAsNumber(root + "ZLPThreshold", self.LookupElement("burst-zlp").DLGGetValue());
        tags.TagGroupSetTagAsNumber(root + "CoreLossThreshold", self.LookupElement("burst-core").DLGGetValue());
    }

    void OnConfigureBurst(object self)
    {
        self.StoreBurst();
        self.QueueCommand("configure_burst");
    }

    void OnArmBurst(object self)
    {
        self.StoreBurst();
        self.QueueCommand("arm_burst");
    }

    void OnDisarmBurst(object self) { self.QueueCommand("disarm_burst"); }
    void OnAbortBurst(object self) { self.QueueCommand("abort_burst"); }
    void StoreOps(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:Ops:";
        tags.TagGroupSetTagAsString(root + "Stage", STEMStageName(self.LookupElement("ops-stage").DLGGetValue()));
        tags.TagGroupSetTagAsString(root + "DarkPath", self.LookupElement("ops-dark-path").DLGGetStringValue());
        tags.TagGroupSetTagAsString(root + "Mask", self.LookupElement("ops-mask").DLGGetStringValue());
    }

    void OnOpsRefresh(object self) { self.QueueCommand("ops_refresh"); }
    void OnOpsPlanMasks(object self) { self.QueueCommand("ops_plan_masks"); }
    void OnOpsAbort(object self) { self.QueueCommand("ops_abort"); }

    void OnOpsSetStage(object self)
    {
        self.StoreOps();
        self.QueueCommand("ops_set_stage");
    }

    void OnOpsApplyDark(object self)
    {
        self.StoreOps();
        if (!OKCancelDialog("Apply this dark on ALL receivers? Each receiver restarts (about a minute, one after the other)."))
            return;
        self.QueueCommand("ops_apply_dark");
    }

    void OnOpsSyncTiles(object self)
    {
        if (!OKCancelDialog("Make every receiver expect exactly the tiles unmasked on the boards? Each receiver restarts."))
            return;
        self.QueueCommand("ops_sync_tiles");
    }

    void OnOpsBringup(object self)
    {
        self.StoreOps();
        if (!OKCancelDialog("Run the full bring-up of BOTH boards with this tile mask? Camera powered up and fibres connected? (about 2-4 minutes; frame alignment is separate)"))
            return;
        self.QueueCommand("ops_bringup");
    }

    void OnInstrumentRefresh(object self) { self.QueueCommand("refresh_instrument"); }
    void OnCameraTemperature(object self) { self.QueueCommand("camera_read_temperature"); }
    void OnCameraBiases(object self) { self.QueueCommand("camera_read_biases"); }
    void OnCameraPowerUp(object self) { self.QueueCommand("camera_power_up"); }
    void OnCameraPowerDown(object self) { self.QueueCommand("camera_power_down"); }
    void OnCameraInsert(object self) { self.QueueCommand("camera_insert"); }
    void OnCameraRetract(object self) { self.QueueCommand("camera_retract"); }
    void OnDetectorLinks(object self) { self.QueueCommand("detector_read_links"); }
    void OnDetectorResync(object self) { self.QueueCommand("detector_resync"); }
    void OnDetectorAutoAlign(object self) { self.QueueCommand("detector_auto_align"); }

    // "Apply ZLP gain...": only the `dsh gain` line is sent (no ADC resync); the viewer and the instrument service
    // both check the six words. HIGH = all 0, LOW = all 0xFFFFFFFF (user 2026-11-13); single bits not understood yet.
    void OnZlpGainApply(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:Camera:";
        number preset = self.LookupElement("gain-preset").DLGGetValue();
        string words = self.LookupElement("gain-words").DLGGetStringValue();
        tags.TagGroupSetTagAsLong(root + "GainPreset", preset);
        tags.TagGroupSetTagAsString(root + "GainWords", words);
        string what = "HIGH (all 0)";
        if (preset == 1) what = "LOW (all 0xFFFFFFFF)";
        if (preset == 2) what = "custom words: " + words;
        if (!STEMReadBoolean(root + "ZlpGainAvailable", 0))
        {
            OKDialog("The instrument service does not offer camera.set_gain (older version or read-only service).");
            return;
        }
        if (!OKCancelDialog("Send ZLP gain " + what + " to the camera head?\n\nOnly the gain line is sent (no ADC resync). Take a new dark afterwards: a dark taken at another gain will not match."))
            return;
        self.QueueCommand("camera_set_gain");
    }

    void StoreScan(object self)
    {
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:Scan:";
        tags.TagGroupSetTagAsLong(root + "PauseCount", self.LookupElement("scan-pause").DLGGetValue());
        tags.TagGroupSetTagAsLong(root + "ReadCount", self.LookupElement("scan-read").DLGGetValue());
        tags.TagGroupSetTagAsLong(root + "PositionsX", self.LookupElement("scan-x").DLGGetValue());
        tags.TagGroupSetTagAsLong(root + "Rows", self.LookupElement("scan-rows").DLGGetValue());
        tags.TagGroupSetTagAsLong(root + "Flyback", self.LookupElement("scan-flyback").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "FlushMemory", self.LookupElement("scan-flush").DLGGetValue());
    }

    void OnConfigureScan(object self) { self.StoreScan(); self.QueueCommand("configure_scan"); }
    void OnStartScan(object self) { self.QueueCommand("start_scan"); }
    void OnStopScan(object self) { self.QueueCommand("stop_scan"); }
    void OnAbortScan(object self) { self.QueueCommand("abort_scan"); }

    taggroup CreateStatusBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("DAQ status", items);
        items.DLGAddElement(STEMLabeledField("DM engine", DLGCreateStringField("waiting", 28).DLGIdentifier("status-engine")));
        items.DLGAddElement(STEMLabeledField("Control", DLGCreateStringField("waiting", 28).DLGIdentifier("status-control")));
        items.DLGAddElement(STEMLabeledField("Acquisition", DLGCreateStringField("unknown", 28).DLGIdentifier("status-acquisition")));
        items.DLGAddElement(STEMLabeledField("Visualization", DLGCreateStringField("unknown", 28).DLGIdentifier("status-visualization")));
        items.DLGAddElement(STEMLabeledField("Burst", DLGCreateStringField("unknown", 28).DLGIdentifier("status-burst")));
        items.DLGAddElement(STEMLabeledField("Instrument", DLGCreateStringField("unknown", 28).DLGIdentifier("status-instrument")));
        items.DLGAddElement(STEMLabeledField("Message", DLGCreateStringField("", 28).DLGIdentifier("status-message")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Start acquisition", "OnStart"), DLGCreatePushButton("Stop acquisition", "OnStop"), DLGCreatePushButton("Refresh", "OnRefresh")));
        items.DLGAddElement(DLGCreatePushButton("Stop DM viewer and close", "OnStopViewer"));
        return box;
    }

    taggroup CreateModeBox(object self)
    {
        string root = STEMRoot() + ":Control:Mode:";
        taggroup items;
        taggroup box = DLGCreateBox("Acquisition mode (same modes as the Qt GUI)", items);
        items.DLGAddElement(STEMLabeledField("Current mode", DLGCreateStringField("state not read yet", 40).DLGIdentifier("mode-current")));
        items.DLGAddElement(DLGCreateLabel("Receiver now:"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge0"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge1"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge2"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge3"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge4"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge5"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge6"));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-badge7"));
        number count = STEMReadNumber(root + "Count", 0);
        number initial = STEMReadNumber(root + "Index", 0);
        taggroup entries;
        taggroup choice = DLGCreateChoice(entries, initial).DLGIdentifier("mode-choice");
        if (count <= 0) choice.DLGAddChoiceItemEntry("(no modes: start stem_dm_viewer.py first)");
        for (number i = 0; i < count; i++)
            choice.DLGAddChoiceItemEntry(STEMReadString(root + "Label" + i, "mode " + i));
        items.DLGAddElement(STEMLabeledField("Switch to", choice));
        items.DLGAddElement(DLGCreateStringField("", 60).DLGIdentifier("mode-desc"));
        items.DLGAddElement(DLGCreatePushButton("Switch mode...", "OnModeSwitch"));
        items.DLGAddElement(STEMLabeledField("Result", DLGCreateStringField("", 48).DLGIdentifier("mode-message")));
        items.DLGAddElement(DLGCreateLabel("Shows exactly what will change before anything is sent. The sensor map is a start-up setting."));
        return box;
    }

    taggroup CreateDarkBox(object self)
    {
        string root = STEMRoot() + ":Control:Ops:";
        taggroup items;
        taggroup box = DLGCreateBox("Dark frame", items);
        items.DLGAddElement(STEMLabeledField("Loaded dark", DLGCreateStringField("", 56).DLGIdentifier("dark-path")));
        items.DLGAddElement(STEMLabeledField("Subtraction", DLGCreateStringField("", 12).DLGIdentifier("dark-subtracting")));
        items.DLGAddElement(STEMLabeledField("Loaded at", DLGCreateStringField("", 24).DLGIdentifier("dark-loaded-at")));
        items.DLGAddElement(STEMLabeledField("Receiver warning", DLGCreateStringField("", 56).DLGIdentifier("dark-rx-warning")));
        items.DLGAddElement(STEMLabeledField("Dark vs settings", DLGCreateStringField("", 56).DLGIdentifier("dark-mismatch")));
        items.DLGAddElement(DLGCreateLabel("Take dark (ops sidecar): raw burst per receiver -> dark built and archived on the dark host."));
        items.DLGAddElement(STEMLabeledField("Note", DLGCreateStringField(STEMReadString(root + "DarkNote", ""), 40).DLGIdentifier("dark-note")));
        items.DLGAddElement(DLGCreateCheckBox("Keep the raw dark bursts", STEMReadBoolean(root + "DarkKeepRaw", 0)).DLGIdentifier("dark-keep-raw"));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Take dark...", "OnTakeDark"), DLGCreatePushButton("Load new dark...", "OnLoadNewDark"), DLGCreatePushButton("Abort", "OnOpsAbort")));
        items.DLGAddElement(STEMLabeledField("Job", DLGCreateStringField("", 40).DLGIdentifier("dark-op-state")));
        items.DLGAddElement(STEMLabeledField("Step", DLGCreateStringField("", 56).DLGIdentifier("dark-op-step")));
        items.DLGAddElement(STEMLabeledField("New dark", DLGCreateStringField("", 56).DLGIdentifier("dark-result")));
        items.DLGAddElement(STEMLabeledField("Archived dark", DLGCreateStringField(STEMReadString(root + "ArchivedDark", ""), 40).DLGIdentifier("dark-archived")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Fill in newest", "OnDarkNewest"), DLGCreatePushButton("Load this dark...", "OnLoadArchivedDark")));
        return box;
    }

    taggroup CreateVisualizationBox(object self)
    {
        string root = STEMRoot() + ":Control:Visualization:";
        taggroup items;
        taggroup box = DLGCreateBox("Thinned visualization", items);
        items.DLGAddElement(DLGCreateCheckBox("Publish products", STEMReadBoolean(root + "Publishing", 1)).DLGIdentifier("viz-publishing"));
        items.DLGAddElement(STEMLabeledField("Processing stage", STEMStageChoice("viz-stage", STEMReadString(root + "ProcessingStage", "corrected"))));
        items.DLGAddElement(STEMLabeledField("Total refresh Hz", DLGCreateRealField(STEMReadNumber(root + "RefreshHz", 1), 10, 3).DLGIdentifier("viz-rate")));
        items.DLGAddElement(STEMLabeledField("Representative frame", DLGCreateIntegerField(STEMReadNumber(root + "RepresentativeFrame", 64), 10).DLGIdentifier("viz-representative")));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Single frame", STEMReadBoolean(root + "IncludeRepresentative", 1)).DLGIdentifier("viz-include-representative"), DLGCreateCheckBox("128-frame sum", STEMReadBoolean(root + "IncludeSum", 1)).DLGIdentifier("viz-include-sum"), DLGCreateCheckBox("Cumulative", STEMReadBoolean(root + "IncludeCumulative", 1)).DLGIdentifier("viz-include-cumulative")));
        items.DLGAddElement(STEMLabeledField("ZLP threshold", DLGCreateRealField(STEMReadNumber(root + "ZLPThreshold", 0), 12, 3).DLGIdentifier("viz-zlp")));
        items.DLGAddElement(STEMLabeledField("CoreLoss threshold", DLGCreateRealField(STEMReadNumber(root + "CoreLossThreshold", 0), 12, 3).DLGIdentifier("viz-core")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Apply visualization settings", "OnApplyVisualization"), DLGCreatePushButton("Restart accumulation", "OnRestartAccumulation")));
        items.DLGAddElement(DLGCreateLabel("Column profiles (spectra) of the sum and the cumulative image open next to the images."));
        return box;
    }

    taggroup CreateBurstBox(object self)
    {
        string root = STEMRoot() + ":Control:Burst:";
        taggroup items;
        taggroup box = DLGCreateBox("Controlled burst capture", items);
        items.DLGAddElement(STEMLabeledField("Processing stage", STEMStageChoice("burst-stage", STEMReadString(root + "ProcessingStage", "corrected"))));
        items.DLGAddElement(STEMLabeledField("File template", DLGCreateStringField(STEMReadString(root + "FilepathTemplate", "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5"), 45).DLGIdentifier("burst-file")));
        items.DLGAddElement(STEMLabeledField("Dataset", DLGCreateStringField(STEMReadString(root + "DatasetName", "/frames"), 24).DLGIdentifier("burst-dataset")));
        items.DLGAddElement(STEMLabeledField("Buckets per capture", DLGCreateIntegerField(STEMReadNumber(root + "BucketsPerCapture", 1), 10).DLGIdentifier("burst-buckets")));
        items.DLGAddElement(STEMLabeledField("Captures per arm (0 unlimited)", DLGCreateIntegerField(STEMReadNumber(root + "CaptureCount", 1), 10).DLGIdentifier("burst-count")));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Re-arm after write", STEMReadBoolean(root + "RearmAfterWrite", 1)).DLGIdentifier("burst-rearm"), DLGCreateCheckBox("Require complete buckets", STEMReadBoolean(root + "StrictComplete", 0)).DLGIdentifier("burst-strict")));
        items.DLGAddElement(STEMLabeledField("ZLP threshold", DLGCreateRealField(STEMReadNumber(root + "ZLPThreshold", 0), 12, 3).DLGIdentifier("burst-zlp")));
        items.DLGAddElement(STEMLabeledField("CoreLoss threshold", DLGCreateRealField(STEMReadNumber(root + "CoreLossThreshold", 0), 12, 3).DLGIdentifier("burst-core")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Apply settings", "OnConfigureBurst"), DLGCreatePushButton("Apply and arm", "OnArmBurst")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Disarm after capture", "OnDisarmBurst"), DLGCreatePushButton("Abort capture", "OnAbortBurst")));
        items.DLGAddElement(STEMLabeledField("Next burst number", DLGCreateStringField("", 44).DLGIdentifier("burst-next")));
        return box;
    }

    taggroup CreateCaptureSetBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("Capture set (N bursts per stage, with manifest; ops sidecar)", items);
        items.DLGAddElement(STEMLabeledField("Stages", DLGCreateStringField(STEMReadString(STEMRoot() + ":Control:Ops:CaptureSpec", "raw:3,dark_subtracted:3,dark_blr:3,corrected:3,thresholded:3"), 56).DLGIdentifier("set-spec")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Run capture set...", "OnCaptureSet"), DLGCreatePushButton("Abort", "OnOpsAbort")));
        items.DLGAddElement(STEMLabeledField("Result", DLGCreateStringField("", 56).DLGIdentifier("set-result")));
        items.DLGAddElement(STEMLabeledField("Message", DLGCreateStringField("", 56).DLGIdentifier("set-message")));
        return box;
    }

    taggroup CreateCameraBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("Camera head and detector links", items);
        items.DLGAddElement(STEMLabeledField("Service", DLGCreateStringField("offline", 28).DLGIdentifier("camera-service")));
        items.DLGAddElement(STEMLabeledField("Mode", DLGCreateStringField("unknown", 28).DLGIdentifier("camera-mode")));
        items.DLGAddElement(STEMLabeledField("Power", DLGCreateStringField("unknown", 28).DLGIdentifier("camera-power")));
        items.DLGAddElement(STEMLabeledField("Insertion", DLGCreateStringField("unknown", 28).DLGIdentifier("camera-insertion")));
        items.DLGAddElement(STEMLabeledField("Maximum valid temp", DLGCreateStringField("unknown", 28).DLGIdentifier("camera-temperature")));
        items.DLGAddElement(STEMLabeledField("Target temperature", DLGCreateStringField("unknown", 28).DLGIdentifier("camera-target")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Power up", "OnCameraPowerUp"), DLGCreatePushButton("Power down", "OnCameraPowerDown")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Insert", "OnCameraInsert"), DLGCreatePushButton("Retract", "OnCameraRetract")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Read temperature", "OnCameraTemperature"), DLGCreatePushButton("Read biases", "OnCameraBiases")));
        taggroup gainEntries;
        taggroup gainChoice = DLGCreateChoice(gainEntries, STEMReadNumber(STEMRoot() + ":Control:Camera:GainPreset", 0)).DLGIdentifier("gain-preset");
        gainChoice.DLGAddChoiceItemEntry("HIGH (all 0)");
        gainChoice.DLGAddChoiceItemEntry("LOW (all 0xFFFFFFFF)");
        gainChoice.DLGAddChoiceItemEntry("Custom words");
        items.DLGAddElement(DLGGroupItems(STEMLabeledField("ZLP gain", gainChoice), DLGCreatePushButton("Apply ZLP gain...", "OnZlpGainApply")));
        items.DLGAddElement(STEMLabeledField("Custom words (6)", DLGCreateStringField(STEMReadString(STEMRoot() + ":Control:Camera:GainWords", "0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000"), 56).DLGIdentifier("gain-words")));
        items.DLGAddElement(DLGCreateStringField("ZLP gain: not reported yet", 72).DLGIdentifier("gain-status"));
        items.DLGAddElement(DLGCreateStringField("", 72).DLGIdentifier("gain-message"));
        items.DLGAddElement(STEMLabeledField("Detector links", DLGCreateStringField("unknown", 28).DLGIdentifier("detector-links")));
        items.DLGAddElement(STEMLabeledField("Synchronized", DLGCreateStringField("no", 28).DLGIdentifier("detector-sync")));
        items.DLGAddElement(STEMLabeledField("Aligned", DLGCreateStringField("no", 28).DLGIdentifier("detector-aligned")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Read links", "OnDetectorLinks"), DLGCreatePushButton("Resync", "OnDetectorResync"), DLGCreatePushButton("Auto-align", "OnDetectorAutoAlign")));
        items.DLGAddElement(STEMLabeledField("Operation", DLGCreateStringField("", 28).DLGIdentifier("operation-name")));
        items.DLGAddElement(STEMLabeledField("State", DLGCreateStringField("idle", 28).DLGIdentifier("operation-state")));
        items.DLGAddElement(STEMLabeledField("Current step", DLGCreateStringField("", 28).DLGIdentifier("operation-step")));
        items.DLGAddElement(STEMLabeledField("Steps complete", DLGCreateIntegerField(0, 8).DLGIdentifier("operation-completed")));
        items.DLGAddElement(STEMLabeledField("Total steps", DLGCreateIntegerField(0, 8).DLGIdentifier("operation-total")));
        items.DLGAddElement(STEMLabeledField("Error", DLGCreateStringField("", 28).DLGIdentifier("operation-error")));
        items.DLGAddElement(DLGCreatePushButton("Refresh instrument state", "OnInstrumentRefresh"));
        return box;
    }

    taggroup CreateOpsBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("Operations (all receivers, via ops sidecar)", items);
        items.DLGAddElement(STEMLabeledField("Sidecar", DLGCreateStringField("unknown", 28).DLGIdentifier("ops-write")));
        items.DLGAddElement(STEMLabeledField("Receivers", DLGCreateStringField("", 40).DLGIdentifier("ops-receivers")));
        items.DLGAddElement(STEMLabeledField("Operation", DLGCreateStringField("", 28).DLGIdentifier("ops-op-name")));
        items.DLGAddElement(STEMLabeledField("State", DLGCreateStringField("idle", 28).DLGIdentifier("ops-op-state")));
        items.DLGAddElement(STEMLabeledField("Step", DLGCreateStringField("", 40).DLGIdentifier("ops-op-step")));
        items.DLGAddElement(STEMLabeledField("Error", DLGCreateStringField("", 40).DLGIdentifier("ops-op-error")));
        items.DLGAddElement(STEMLabeledField("Message", DLGCreateStringField("", 40).DLGIdentifier("ops-message")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Refresh", "OnOpsRefresh"), DLGCreatePushButton("Abort operation", "OnOpsAbort")));
        items.DLGAddElement(STEMLabeledField("Tile mask (hex)", DLGCreateStringField(STEMReadString(STEMRoot() + ":Control:Ops:Mask", "0x03f00000"), 14).DLGIdentifier("ops-mask")));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Plan automatic mask (read only)", "OnOpsPlanMasks"), DLGCreatePushButton("Full bring-up", "OnOpsBringup")));
        items.DLGAddElement(STEMLabeledField("Mask plan", DLGCreateStringField("", 40).DLGIdentifier("ops-plan")));
        items.DLGAddElement(STEMLabeledField("Dark (container path)", DLGCreateStringField(STEMReadString(STEMRoot() + ":Control:Ops:DarkPath", "/data/darks/"), 40).DLGIdentifier("ops-dark-path")));
        items.DLGAddElement(DLGCreatePushButton("Apply dark on all receivers", "OnOpsApplyDark"));
        items.DLGAddElement(STEMLabeledField("Display stage", STEMStageChoice("ops-stage", STEMReadString(STEMRoot() + ":Control:Ops:Stage", "dark_subtracted"))));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Set stage on all receivers", "OnOpsSetStage"), DLGCreatePushButton("Sync receiver tiles", "OnOpsSyncTiles")));
        return box;
    }

    taggroup CreateScanBox(object self)
    {
        string root = STEMRoot() + ":Control:Scan:";
        taggroup items;
        taggroup box = DLGCreateBox("Mock scan configuration and control", items);
        items.DLGAddElement(STEMLabeledField("State", DLGCreateStringField("idle", 28).DLGIdentifier("scan-state")));
        items.DLGAddElement(STEMLabeledField("Scan number", DLGCreateIntegerField(0, 10).DLGIdentifier("scan-number")));
        items.DLGAddElement(STEMLabeledField("Expected frames", DLGCreateIntegerField(0, 12).DLGIdentifier("scan-expected")));
        items.DLGAddElement(STEMLabeledField("Received frames", DLGCreateIntegerField(0, 12).DLGIdentifier("scan-received")));
        items.DLGAddElement(STEMLabeledField("Pause count", DLGCreateIntegerField(STEMReadNumber(root + "PauseCount", 200), 10).DLGIdentifier("scan-pause")));
        items.DLGAddElement(STEMLabeledField("Read count", DLGCreateIntegerField(STEMReadNumber(root + "ReadCount", 1), 10).DLGIdentifier("scan-read")));
        items.DLGAddElement(STEMLabeledField("X positions", DLGCreateIntegerField(STEMReadNumber(root + "PositionsX", 1), 10).DLGIdentifier("scan-x")));
        items.DLGAddElement(STEMLabeledField("Rows", DLGCreateIntegerField(STEMReadNumber(root + "Rows", 1), 10).DLGIdentifier("scan-rows")));
        items.DLGAddElement(STEMLabeledField("Flyback", DLGCreateIntegerField(STEMReadNumber(root + "Flyback", 100), 10).DLGIdentifier("scan-flyback")));
        items.DLGAddElement(DLGCreateCheckBox("Flush detector memory", STEMReadBoolean(root + "FlushMemory", 1)).DLGIdentifier("scan-flush"));
        items.DLGAddElement(DLGCreatePushButton("Apply scan configuration", "OnConfigureScan"));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Start scan", "OnStartScan"), DLGCreatePushButton("Stop scan", "OnStopScan"), DLGCreatePushButton("Abort scan", "OnAbortScan")));
        return box;
    }

    taggroup CreateTemperatureBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("Camera Q/B/HS probe readings", items);
        items.DLGAddElement(DLGCreateLabel("Board/head probes; names follow dsh output."));
        items.DLGAddElement(STEMLabeledField("Read status / UTC", DLGCreateStringField("not read", 40).DLGIdentifier("temperature-read-status")));
        items.DLGAddElement(STEMLabeledField("Warning", DLGCreateStringField("", 40).DLGIdentifier("temperature-warning")));
        items.DLGAddElement(STEMLabeledField("Q1", DLGCreateStringField("not read", 20).DLGIdentifier("temp-Q1")));
        items.DLGAddElement(STEMLabeledField("Q2", DLGCreateStringField("not read", 20).DLGIdentifier("temp-Q2")));
        items.DLGAddElement(STEMLabeledField("Q3", DLGCreateStringField("not read", 20).DLGIdentifier("temp-Q3")));
        items.DLGAddElement(STEMLabeledField("Q4", DLGCreateStringField("not read", 20).DLGIdentifier("temp-Q4")));
        items.DLGAddElement(STEMLabeledField("B1", DLGCreateStringField("not read", 20).DLGIdentifier("temp-B1")));
        items.DLGAddElement(STEMLabeledField("B2", DLGCreateStringField("not read", 20).DLGIdentifier("temp-B2")));
        items.DLGAddElement(STEMLabeledField("HS1", DLGCreateStringField("not read", 20).DLGIdentifier("temp-HS1")));
        items.DLGAddElement(STEMLabeledField("HS2", DLGCreateStringField("not read", 20).DLGIdentifier("temp-HS2")));
        items.DLGAddElement(DLGCreatePushButton("Read temperatures", "OnCameraTemperature"));
        items.DLGAddElement(DLGCreatePushButton("Refresh displayed readings", "OnRefresh"));
        return box;
    }

    taggroup CreateBiasBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("Measured biases and supply rails", items);
        items.DLGAddElement(STEMLabeledField("Read status / UTC", DLGCreateStringField("not read", 40).DLGIdentifier("bias-read-status")));
        items.DLGAddElement(STEMLabeledField("DVDD18", DLGCreateStringField("not read", 20).DLGIdentifier("bias-DVDD18")));
        items.DLGAddElement(STEMLabeledField("DVDD33", DLGCreateStringField("not read", 20).DLGIdentifier("bias-DVDD33")));
        items.DLGAddElement(STEMLabeledField("DVDD2", DLGCreateStringField("not read", 20).DLGIdentifier("bias-DVDD2")));
        items.DLGAddElement(STEMLabeledField("LVDSBIAS", DLGCreateStringField("not read", 20).DLGIdentifier("bias-LVDSBIAS")));
        items.DLGAddElement(STEMLabeledField("AVDD", DLGCreateStringField("not read", 20).DLGIdentifier("bias-AVDD")));
        items.DLGAddElement(STEMLabeledField("VDDP", DLGCreateStringField("not read", 20).DLGIdentifier("bias-VDDP")));
        items.DLGAddElement(STEMLabeledField("VDDR", DLGCreateStringField("not read", 20).DLGIdentifier("bias-VDDR")));
        items.DLGAddElement(STEMLabeledField("VGUARD", DLGCreateStringField("not read", 20).DLGIdentifier("bias-VGUARD")));
        items.DLGAddElement(STEMLabeledField("BIASN", DLGCreateStringField("not read", 20).DLGIdentifier("bias-BIASN")));
        items.DLGAddElement(STEMLabeledField("BIASP", DLGCreateStringField("not read", 20).DLGIdentifier("bias-BIASP")));
        items.DLGAddElement(STEMLabeledField("N3BUF", DLGCreateStringField("not read", 20).DLGIdentifier("bias-N3BUF")));
        items.DLGAddElement(STEMLabeledField("OSBUF", DLGCreateStringField("not read", 20).DLGIdentifier("bias-OSBUF")));
        items.DLGAddElement(DLGCreatePushButton("Read biases", "OnCameraBiases"));
        items.DLGAddElement(DLGCreatePushButton("Refresh displayed readings", "OnRefresh"));
        return box;
    }

    taggroup CreateLinkBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("FPGA register 420 observations", items);
        items.DLGAddElement(DLGCreateLabel("Latched flags; this read does not reset or clear them."));
        items.DLGAddElement(STEMLabeledField("Read status / UTC", DLGCreateStringField("not read", 40).DLGIdentifier("link-read-status")));
        items.DLGAddElement(STEMLabeledField("Module 0", DLGCreateStringField("not read", 50).DLGIdentifier("link-0")));
        items.DLGAddElement(STEMLabeledField("Module 1", DLGCreateStringField("not read", 50).DLGIdentifier("link-1")));
        items.DLGAddElement(STEMLabeledField("Module 2", DLGCreateStringField("not read", 50).DLGIdentifier("link-2")));
        items.DLGAddElement(STEMLabeledField("Module 3", DLGCreateStringField("not read", 50).DLGIdentifier("link-3")));
        items.DLGAddElement(STEMLabeledField("Module 4", DLGCreateStringField("not read", 50).DLGIdentifier("link-4")));
        items.DLGAddElement(STEMLabeledField("Module 5", DLGCreateStringField("not read", 50).DLGIdentifier("link-5")));
        items.DLGAddElement(STEMLabeledField("Module 6", DLGCreateStringField("not read", 50).DLGIdentifier("link-6")));
        items.DLGAddElement(STEMLabeledField("Module 7", DLGCreateStringField("not read", 50).DLGIdentifier("link-7")));
        items.DLGAddElement(DLGCreatePushButton("Read link status", "OnDetectorLinks"));
        items.DLGAddElement(DLGCreatePushButton("Refresh displayed readings", "OnRefresh"));
        return box;
    }

    taggroup CreateExtraBiasBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("Additional rails and summed bias currents", items);
        items.DLGAddElement(DLGCreateLabel("Shares the Biases tab read; units come from the camera."));
        items.DLGAddElement(STEMLabeledField("LVDSB_SUM", DLGCreateStringField("not read", 20).DLGIdentifier("bias-LVDSB_SUM")));
        items.DLGAddElement(STEMLabeledField("3V3DIG", DLGCreateStringField("not read", 20).DLGIdentifier("bias-3V3DIG")));
        items.DLGAddElement(STEMLabeledField("3V3_ANA", DLGCreateStringField("not read", 20).DLGIdentifier("bias-3V3_ANA")));
        items.DLGAddElement(STEMLabeledField("3V3_EPR", DLGCreateStringField("not read", 20).DLGIdentifier("bias-3V3_EPR")));
        items.DLGAddElement(STEMLabeledField("4V3", DLGCreateStringField("not read", 20).DLGIdentifier("bias-4V3")));
        items.DLGAddElement(STEMLabeledField("2V8", DLGCreateStringField("not read", 20).DLGIdentifier("bias-2V8")));
        items.DLGAddElement(STEMLabeledField("2V0", DLGCreateStringField("not read", 20).DLGIdentifier("bias-2V0")));
        items.DLGAddElement(STEMLabeledField("M2V5", DLGCreateStringField("not read", 20).DLGIdentifier("bias-M2V5")));
        items.DLGAddElement(STEMLabeledField("BIASN_SUM", DLGCreateStringField("not read", 20).DLGIdentifier("bias-BIASN_SUM")));
        items.DLGAddElement(STEMLabeledField("BIASP_SUM", DLGCreateStringField("not read", 20).DLGIdentifier("bias-BIASP_SUM")));
        items.DLGAddElement(STEMLabeledField("N3BUF_SUM", DLGCreateStringField("not read", 20).DLGIdentifier("bias-N3BUF_SUM")));
        items.DLGAddElement(STEMLabeledField("OSBUF_SUM", DLGCreateStringField("not read", 20).DLGIdentifier("bias-OSBUF_SUM")));
        items.DLGAddElement(DLGCreatePushButton("Read biases", "OnCameraBiases"));
        items.DLGAddElement(DLGCreatePushButton("Refresh displayed readings", "OnRefresh"));
        return box;
    }

    taggroup CreateDialog(object self)
    {
        taggroup items;
        taggroup dialog = DLGCreateDialog("STEM DAQ Control", items);
        taggroup tabs = DLGCreateTabList(0);
        taggroup statusTab = tabs.DLGAddTab("Status");
        taggroup modeTab = tabs.DLGAddTab("Mode");
        taggroup darkTab = tabs.DLGAddTab("Dark");
        taggroup visualizationTab = tabs.DLGAddTab("Visualization");
        taggroup burstTab = tabs.DLGAddTab("Burst");
        taggroup cameraTab = tabs.DLGAddTab("Camera");
        taggroup opsTab = tabs.DLGAddTab("Ops");
        taggroup scanTab = tabs.DLGAddTab("Scan");
        taggroup temperatureTab = tabs.DLGAddTab("Temps");
        taggroup biasTab = tabs.DLGAddTab("Biases");
        taggroup extraBiasTab = tabs.DLGAddTab("Rails");
        taggroup linkTab = tabs.DLGAddTab("Links");
        statusTab.DLGAddElement(self.CreateStatusBox());
        modeTab.DLGAddElement(self.CreateModeBox());
        darkTab.DLGAddElement(self.CreateDarkBox());
        visualizationTab.DLGAddElement(self.CreateVisualizationBox());
        burstTab.DLGAddElement(self.CreateBurstBox());
        burstTab.DLGAddElement(self.CreateCaptureSetBox());
        cameraTab.DLGAddElement(self.CreateCameraBox());
        opsTab.DLGAddElement(self.CreateOpsBox());
        scanTab.DLGAddElement(self.CreateScanBox());
        temperatureTab.DLGAddElement(self.CreateTemperatureBox());
        biasTab.DLGAddElement(self.CreateBiasBox());
        extraBiasTab.DLGAddElement(self.CreateExtraBiasBox());
        linkTab.DLGAddElement(self.CreateLinkBox());
        taggroup wrapper = DLGCreateGroup();
        wrapper.DLGAddElement(tabs);
        items.DLGAddElement(wrapper);
        return dialog;
    }

    object Init(object self)
    {
        self.super.Init(self.CreateDialog());
        modeWaitSequence = 0;
        modeWaitTicks = 0;
        newestWaiting = 0;
        newestWaitSequence = 0;
        newestWaitTicks = 0;
        tickTask = AddMainThreadPeriodicTask(self, "OnTick", 0.5);
        return self;
    }
}

{
    object palette = Alloc(STEMDAQControlPalette).Init();
    palette.Display("STEM DAQ Control");
}
