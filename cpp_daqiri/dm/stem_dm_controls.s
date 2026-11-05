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

string STEMSlowFaultName(number index)
{
    if (index == 1) return "stalled";
    if (index == 2) return "unsynchronized";
    if (index == 3) return "timeout";
    if (index == 4) return "malformed_reply";
    if (index == 5) return "missing_firmware";
    if (index == 6) return "readback_mismatch";
    return "healthy";
}

class STEMDAQControlPalette : UIFrame
{
    void RequestViewerStop(object self)
    {
        GetPersistentTagGroup().TagGroupSetTagAsBoolean(STEMRoot() + ":Viewer:StopRequested", 1);
    }

    ~STEMDAQControlPalette(object self)
    {
        self.RequestViewerStop();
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
        self.RefreshSlowFields();
        self.RefreshStatus();
    }

    void OnStart(object self) { self.QueueCommand("start_acquisition"); }
    void OnStop(object self) { self.QueueCommand("stop_acquisition"); }
    void OnRefresh(object self) { self.ReloadSettings(); }
    void OnStopViewer(object self) { self.RequestViewerStop(); self.Close(); }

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
        tags.TagGroupSetTagAsNumber(root + "ZLPThreshold", self.LookupElement("viz-zlp").DLGGetValue());
        tags.TagGroupSetTagAsNumber(root + "CoreLossThreshold", self.LookupElement("viz-core").DLGGetValue());
    }

    void OnApplyVisualization(object self)
    {
        self.StoreVisualization();
        self.QueueCommand("apply_visualization");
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

    string SlowBoardRoot(object self)
    {
        if (self.LookupElement("slow-board").DLGGetValue() == 1) return STEMRoot() + ":Control:SlowControl:Board1:";
        return STEMRoot() + ":Control:SlowControl:Board0:";
    }

    void StoreSlowBoard(object self)
    {
        GetPersistentTagGroup().TagGroupSetTagAsLong(STEMRoot() + ":Control:SlowControl:BoardId", self.LookupElement("slow-board").DLGGetValue());
    }

    void RefreshSlowFields(object self)
    {
        string root = self.SlowBoardRoot();
        self.DLGValue("slow-label", STEMReadString(root + "Label", "not configured"));
        self.DLGValue("slow-read-status", STEMReadString(root + "ReadStatus", "not read"));
        self.DLGValue("slow-actual", STEMReadString(root + "ActualMask", "not read"));
        self.DLGValue("slow-last-request", STEMReadString(root + "RequestedMask", "none"));
        self.DLGValue("slow-verified", STEMReadString(root + "Verified", "no request"));
        self.DLGValue("slow-summary", STEMReadString(root + "Summary", "not read"));
        self.DLGValue("slow-input0", STEMReadString(root + "Input0", "not read"));
        self.DLGValue("slow-input1", STEMReadString(root + "Input1", "not read"));
        self.DLGValue("slow-input2", STEMReadString(root + "Input2", "not read"));
        self.DLGValue("slow-input3", STEMReadString(root + "Input3", "not read"));
        self.DLGValue("slow-input4", STEMReadString(root + "Input4", "not read"));
        self.DLGValue("slow-input5", STEMReadString(root + "Input5", "not read"));
        self.DLGValue("slow-input6", STEMReadString(root + "Input6", "not read"));
        self.DLGValue("slow-input7", STEMReadString(root + "Input7", "not read"));
    }

    void OnSlowRead(object self) { self.StoreSlowBoard(); self.QueueCommand("slow_read"); }

    void OnSlowLoad(object self)
    {
        string actual = self.SlowBoardRoot();
        if (!STEMReadBoolean(actual + "ActualKnown", 0))
        {
            self.DLGValue("status-message", "Read the selected board before loading its mask");
            return;
        }
        self.StoreSlowBoard();
        GetPersistentTagGroup().TagGroupSetTagAsLong(STEMRoot() + ":Control:SlowControl:DraftBoardId", self.LookupElement("slow-board").DLGGetValue());
        self.DLGValue("slow-enable0", STEMReadBoolean(actual + "ActualEnabled0", 1));
        self.DLGValue("slow-enable1", STEMReadBoolean(actual + "ActualEnabled1", 1));
        self.DLGValue("slow-enable2", STEMReadBoolean(actual + "ActualEnabled2", 1));
        self.DLGValue("slow-enable3", STEMReadBoolean(actual + "ActualEnabled3", 1));
        self.DLGValue("slow-enable4", STEMReadBoolean(actual + "ActualEnabled4", 1));
        self.DLGValue("slow-enable5", STEMReadBoolean(actual + "ActualEnabled5", 1));
        self.DLGValue("slow-enable6", STEMReadBoolean(actual + "ActualEnabled6", 1));
        self.DLGValue("slow-enable7", STEMReadBoolean(actual + "ActualEnabled7", 1));
        self.RefreshSlowFields();
    }

    void OnSlowApply(object self)
    {
        self.StoreSlowBoard();
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:SlowControl:";
        tags.TagGroupSetTagAsBoolean(root + "Enabled0", self.LookupElement("slow-enable0").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled1", self.LookupElement("slow-enable1").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled2", self.LookupElement("slow-enable2").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled3", self.LookupElement("slow-enable3").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled4", self.LookupElement("slow-enable4").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled5", self.LookupElement("slow-enable5").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled6", self.LookupElement("slow-enable6").DLGGetValue());
        tags.TagGroupSetTagAsBoolean(root + "Enabled7", self.LookupElement("slow-enable7").DLGGetValue());
        self.QueueCommand("slow_apply");
    }

    void OnSlowFault(object self)
    {
        self.StoreSlowBoard();
        taggroup tags = GetPersistentTagGroup();
        string root = STEMRoot() + ":Control:SlowControl:";
        tags.TagGroupSetTagAsString(root + "Scenario", STEMSlowFaultName(self.LookupElement("slow-fault").DLGGetValue()));
        tags.TagGroupSetTagAsLong(root + "FaultInput", self.LookupElement("slow-fault-input").DLGGetValue());
        self.QueueCommand("slow_fault");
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

    taggroup CreateVisualizationBox(object self)
    {
        string root = STEMRoot() + ":Control:Visualization:";
        taggroup items;
        taggroup box = DLGCreateBox("Thinned visualization", items);
        items.DLGAddElement(DLGCreateCheckBox("Publish products", STEMReadBoolean(root + "Publishing", 1)).DLGIdentifier("viz-publishing"));
        items.DLGAddElement(STEMLabeledField("Processing stage", STEMStageChoice("viz-stage", STEMReadString(root + "ProcessingStage", "corrected"))));
        items.DLGAddElement(STEMLabeledField("Total refresh Hz", DLGCreateRealField(STEMReadNumber(root + "RefreshHz", 1), 10, 3).DLGIdentifier("viz-rate")));
        items.DLGAddElement(STEMLabeledField("Representative frame", DLGCreateIntegerField(STEMReadNumber(root + "RepresentativeFrame", 64), 10).DLGIdentifier("viz-representative")));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Single frame", STEMReadBoolean(root + "IncludeRepresentative", 1)).DLGIdentifier("viz-include-representative"), DLGCreateCheckBox("128-frame sum", STEMReadBoolean(root + "IncludeSum", 1)).DLGIdentifier("viz-include-sum")));
        items.DLGAddElement(STEMLabeledField("ZLP threshold", DLGCreateRealField(STEMReadNumber(root + "ZLPThreshold", 0), 12, 3).DLGIdentifier("viz-zlp")));
        items.DLGAddElement(STEMLabeledField("CoreLoss threshold", DLGCreateRealField(STEMReadNumber(root + "CoreLossThreshold", 0), 12, 3).DLGIdentifier("viz-core")));
        items.DLGAddElement(DLGCreatePushButton("Apply visualization settings", "OnApplyVisualization"));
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

    taggroup CreateSlowMaskBox(object self)
    {
        string root = STEMRoot() + ":Control:SlowControl:";
        taggroup items;
        taggroup box = DLGCreateBox("SIMULATED input masks - no physical writes", items);
        taggroup entries;
        taggroup boards = DLGCreateChoice(entries, STEMReadNumber(root + "BoardId", 0)).DLGIdentifier("slow-board");
        boards.DLGAddChoiceItemEntry("Board 0 - Top (configured)");
        boards.DLGAddChoiceItemEntry("Board 1 - Bottom (configured)");
        items.DLGAddElement(STEMLabeledField("Board", boards));
        items.DLGAddElement(DLGCreateLabel("Read, Refresh, then Load actual before editing a board."));
        items.DLGAddElement(STEMLabeledField("Actual disable mask", DLGCreateStringField("not read", 16).DLGIdentifier("slow-actual")));
        items.DLGAddElement(STEMLabeledField("Last server request", DLGCreateStringField("none", 16).DLGIdentifier("slow-last-request")));
        items.DLGAddElement(STEMLabeledField("Readback verified", DLGCreateStringField("no request", 16).DLGIdentifier("slow-verified")));
        items.DLGAddElement(DLGCreateLabel("Checked = input enabled (mask bit 0), not Ethernet ports."));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Input 0 enabled", 1).DLGIdentifier("slow-enable0"), DLGCreateCheckBox("Input 1 enabled", 1).DLGIdentifier("slow-enable1")));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Input 2 enabled", 1).DLGIdentifier("slow-enable2"), DLGCreateCheckBox("Input 3 enabled", 1).DLGIdentifier("slow-enable3")));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Input 4 enabled", 1).DLGIdentifier("slow-enable4"), DLGCreateCheckBox("Input 5 enabled", 1).DLGIdentifier("slow-enable5")));
        items.DLGAddElement(DLGGroupItems(DLGCreateCheckBox("Input 6 enabled", 1).DLGIdentifier("slow-enable6"), DLGCreateCheckBox("Input 7 enabled", 1).DLGIdentifier("slow-enable7")));
        items.DLGAddElement(DLGCreatePushButton("Read selected board status", "OnSlowRead"));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Load actual mask", "OnSlowLoad"), DLGCreatePushButton("Apply simulated mask", "OnSlowApply")));
        items.DLGAddElement(DLGCreatePushButton("Refresh displayed readings", "OnRefresh"));
        return box;
    }

    taggroup CreateSlowStatusBox(object self)
    {
        taggroup items;
        taggroup box = DLGCreateBox("SIMULATED JESD / readout status", items);
        items.DLGAddElement(DLGCreateLabel("Select the board on Input mask. JESD active-high is assumed."));
        items.DLGAddElement(STEMLabeledField("Selected board", DLGCreateStringField("not configured", 30).DLGIdentifier("slow-label")));
        items.DLGAddElement(STEMLabeledField("Read status / UTC", DLGCreateStringField("not read", 45).DLGIdentifier("slow-read-status")));
        items.DLGAddElement(STEMLabeledField("Readout", DLGCreateStringField("not read", 55).DLGIdentifier("slow-summary")));
        items.DLGAddElement(STEMLabeledField("Input 0", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input0")));
        items.DLGAddElement(STEMLabeledField("Input 1", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input1")));
        items.DLGAddElement(STEMLabeledField("Input 2", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input2")));
        items.DLGAddElement(STEMLabeledField("Input 3", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input3")));
        items.DLGAddElement(STEMLabeledField("Input 4", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input4")));
        items.DLGAddElement(STEMLabeledField("Input 5", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input5")));
        items.DLGAddElement(STEMLabeledField("Input 6", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input6")));
        items.DLGAddElement(STEMLabeledField("Input 7", DLGCreateStringField("not read", 45).DLGIdentifier("slow-input7")));
        taggroup entries;
        taggroup faults = DLGCreateChoice(entries, 0).DLGIdentifier("slow-fault");
        faults.DLGAddChoiceItemEntry("healthy");
        faults.DLGAddChoiceItemEntry("stalled");
        faults.DLGAddChoiceItemEntry("unsynchronized");
        faults.DLGAddChoiceItemEntry("timeout");
        faults.DLGAddChoiceItemEntry("malformed_reply");
        faults.DLGAddChoiceItemEntry("missing_firmware");
        faults.DLGAddChoiceItemEntry("readback_mismatch");
        items.DLGAddElement(STEMLabeledField("Emulator condition", faults));
        items.DLGAddElement(STEMLabeledField("Affected input 0-7", DLGCreateIntegerField(6, 6).DLGIdentifier("slow-fault-input")));
        items.DLGAddElement(DLGCreatePushButton("Set simulated condition", "OnSlowFault"));
        items.DLGAddElement(DLGGroupItems(DLGCreatePushButton("Read board status", "OnSlowRead"), DLGCreatePushButton("Refresh", "OnRefresh")));
        return box;
    }

    taggroup CreateDialog(object self)
    {
        taggroup items;
        taggroup dialog = DLGCreateDialog("STEM DAQ Control", items);
        taggroup tabs = DLGCreateTabList(0);
        taggroup statusTab = tabs.DLGAddTab("Status");
        taggroup visualizationTab = tabs.DLGAddTab("Visualization");
        taggroup burstTab = tabs.DLGAddTab("Burst");
        taggroup cameraTab = tabs.DLGAddTab("Camera");
        taggroup scanTab = tabs.DLGAddTab("Scan");
        taggroup temperatureTab = tabs.DLGAddTab("Temps");
        taggroup biasTab = tabs.DLGAddTab("Biases");
        taggroup extraBiasTab = tabs.DLGAddTab("Rails");
        taggroup linkTab = tabs.DLGAddTab("Links");
        statusTab.DLGAddElement(self.CreateStatusBox());
        visualizationTab.DLGAddElement(self.CreateVisualizationBox());
        burstTab.DLGAddElement(self.CreateBurstBox());
        cameraTab.DLGAddElement(self.CreateCameraBox());
        scanTab.DLGAddElement(self.CreateScanBox());
        temperatureTab.DLGAddElement(self.CreateTemperatureBox());
        biasTab.DLGAddElement(self.CreateBiasBox());
        extraBiasTab.DLGAddElement(self.CreateExtraBiasBox());
        taggroup linkPages = DLGCreateTabList(0);
        taggroup legacyLinks = linkPages.DLGAddTab("Legacy links");
        taggroup inputMasks = linkPages.DLGAddTab("Input mask");
        taggroup jesdStatus = linkPages.DLGAddTab("JESD status");
        legacyLinks.DLGAddElement(self.CreateLinkBox());
        inputMasks.DLGAddElement(self.CreateSlowMaskBox());
        jesdStatus.DLGAddElement(self.CreateSlowStatusBox());
        taggroup linkWrapper = DLGCreateGroup();
        linkWrapper.DLGAddElement(linkPages);
        linkTab.DLGAddElement(linkWrapper);
        taggroup wrapper = DLGCreateGroup();
        wrapper.DLGAddElement(tabs);
        items.DLGAddElement(wrapper);
        return dialog;
    }

    object Init(object self)
    {
        self.super.Init(self.CreateDialog());
        return self;
    }
}

{
    object palette = Alloc(STEMDAQControlPalette).Init();
    palette.Display("STEM DAQ Control");
}
