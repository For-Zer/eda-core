"""End-to-end Week 1 CLI technical verification for eda-core.

Tests in a single headless CLI session (and destroys the session on exit):
1. Environment & project roots check
2. Create temporary .eprj3 project
3. Search LCSC part C25804 (10k 0603 resistor) via LIB_Device.getByLcscIds
4. Place component via SCH_SourcePrimitiveComponent.add + waitForPersistReady + waitForAllDocsConsistent
5. Export JLCEDA JSON netlist via SCH_Netlist.getNetlist('JLCEDA')
6. Open PCB, draw BoardOutline + rounded-corner cutout slot + circular hole on BOARD_OUTLINE (layer 11)
7. Read back PCB polylines, run PCB_Drc.check, and export Gerber ZIP via PCB_ManufactureData.getGerberFile()
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eda_core.cli import EdaCliClient

JS_VERIFY = r"""
const report = {};

// 1. Environment & roots
report.env = {
  version: eda.sys_Environment.getEditorCurrentVersion(),
  isClient: eda.sys_Environment.isClient(),
  isHalfOfflineMode: eda.sys_Environment.isHalfOfflineMode(),
  projectsPaths: await eda.sys_FileSystem.getProjectsPaths(),
};

// 2. Create temporary project
const projName = 'eda_core_smoke_' + Date.now();
const projectUuid = await eda.dmt_Project.createProject(projName, projName, undefined, undefined, 'eda-core CLI smoke test');
await eda.dmt_Project.waitForReady(projectUuid, 60000);
const opened = await eda.dmt_Project.openProject(projectUuid);
await eda.dmt_Project.waitForReady(projectUuid, 60000);
const projInfo = await eda.dmt_Project.getCurrentProjectInfo();
report.project = { projName, projectUuid, opened, currentUuid: projInfo?.uuid, friendlyName: projInfo?.friendlyName };

// 3. Search LCSC part C25804
const devices = await eda.lib_Device.getByLcscIds(['C25804']);
const dev = Array.isArray(devices) ? devices[0] : devices;
if (!dev) throw new Error('LCSC part C25804 not found');
report.lcscSearch = {
  uuid: dev.uuid,
  libraryUuid: dev.libraryUuid,
  name: dev.name,
  supplierId: dev.supplierId || dev.lcscId || 'C25804',
};

// 4. Wait for default schematic & page to appear, then place via Source API
let schematics = [];
for (let i = 0; i < 15; i++) {
  schematics = (await eda.dmt_Schematic.getAllSchematicsInfo()) || [];
  if (schematics.length > 0 && schematics[0].page && schematics[0].page.length > 0) break;
  await new Promise((r) => setTimeout(r, 400));
}
if (schematics.length === 0) {
  await eda.dmt_Board.createBoard();
  await eda.dmt_Project.waitForReady(projectUuid, 60000);
  schematics = (await eda.dmt_Schematic.getAllSchematicsInfo()) || [];
}
const sch = schematics[0];
const pages = sch.page || (await eda.dmt_Schematic.getAllSchematicPagesInfo());
const page = pages[0];
const tabId = await eda.dmt_EditorControl.openDocument(page.uuid);
if (tabId) await eda.dmt_EditorControl.waitForDocumentReady(tabId, 30000);

const addRes = await eda.sch_SourcePrimitiveComponent.add({
  projectId: projInfo.uuid,
  schematicName: sch.name,
  pageName: page.name,
  libraryUuid: dev.libraryUuid,
  name: dev.name,
  x: 400,
  y: -300,
  designator: 'R1',
});
if (!addRes || !addRes.ok) {
  throw new Error('SCH_SourcePrimitiveComponent.add failed: ' + JSON.stringify(addRes));
}
const persistRes = await eda.sch_SourceDocument.waitForPersistReady({ projectId: projInfo.uuid, timeoutMs: 30000 });
const consistentRes = await eda.sch_Document.waitForAllDocsConsistent({ timeoutMs: 30000 });
report.schematicPlace = {
  addOk: addRes.ok,
  primitiveId: addRes.value?.primitiveId || addRes.value?.id || addRes.value,
  persistOk: persistRes?.ok,
  consistent: consistentRes,
};

// 5. Export netlist
const netlistRaw = await eda.sch_Netlist.getNetlist('JLCEDA');
const netlistObj = typeof netlistRaw === 'string' ? JSON.parse(netlistRaw) : netlistRaw;
const compCount = Array.isArray(netlistObj?.components) ? netlistObj.components.length : Object.keys(netlistObj || {}).length;
report.netlist = {
  format: 'JLCEDA',
  rawLength: typeof netlistRaw === 'string' ? netlistRaw.length : JSON.stringify(netlistRaw).length,
  componentCount: compCount,
  sampleKeys: Object.keys(netlistObj || {}).slice(0, 8),
};

// 6. Open PCB & create BoardOutline + Rounded Cutout Slot + Circular Hole
let pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
if (!pcbs || pcbs.length === 0) {
  await eda.dmt_Pcb.createPcb();
  await eda.dmt_Project.waitForReady(projectUuid, 60000);
  pcbs = await eda.dmt_Pcb.getAllPcbsInfo();
}
const pcb = pcbs[0];
const pcbTabId = await eda.dmt_EditorControl.openDocument(pcb.uuid);
if (pcbTabId) await eda.dmt_EditorControl.waitForDocumentReady(pcbTabId, 30000);

// Note: PCB canvas units in EasyEDA Pro are typically mil (1 mm = 39.3701 mil)
const outerPoly = eda.pcb_MathPolygon.createPolygon(['R', 0, 0, 2000, 1200, 0, 80]);
const slotPoly = eda.pcb_MathPolygon.createPolygon(['R', 300, -300, 500, 300, 0, 40]);
const holePoly = eda.pcb_MathPolygon.createPolygon(['CIRCLE', 1500, -600, 100]);

const pOuter = await eda.pcb_PrimitivePolyline.create('', EPCB_LayerId.BOARD_OUTLINE, outerPoly, 10);
const pSlot = await eda.pcb_PrimitivePolyline.create('', EPCB_LayerId.BOARD_OUTLINE, slotPoly, 10);
const pHole = await eda.pcb_PrimitivePolyline.create('', EPCB_LayerId.BOARD_OUTLINE, holePoly, 10);

const allPolylines = await eda.pcb_PrimitivePolyline.getAll();
const drcPass = await eda.pcb_Drc.check(true, false, false);

// 7. Export Gerber ZIP
const gerberFile = await eda.pcb_ManufactureData.getGerberFile('smoke_gerber.zip');
let gerberBase64 = '';
let gerberSize = 0;
if (gerberFile) {
  gerberSize = gerberFile.size || 0;
  gerberBase64 = await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1] || '');
    reader.readAsDataURL(gerberFile);
  });
}

report.pcb = {
  pcbUuid: pcb.uuid,
  outerCreated: Boolean(pOuter),
  slotCreated: Boolean(pSlot),
  holeCreated: Boolean(pHole),
  polylineCount: Array.isArray(allPolylines) ? allPolylines.length : -1,
  drcPass,
  gerberSize,
  gerberHasData: gerberBase64.length > 0,
};

// Cleanup: delete temporary test project
let deleted = false;
try {
  deleted = await eda.dmt_Project.deleteProject(projectUuid);
} catch (e) {
  report.cleanupError = String(e);
}
report.cleanupDeleted = deleted;
report.gerberBase64 = gerberBase64;
return report;
"""


def main() -> None:
    cli = EdaCliClient.detect()
    print(f"Using CLI: {cli.executable}")
    sess = cli.open_session(headless=True)
    sid = sess["sessionId"]
    print(f"Opened headless session: {sid}")
    t0 = time.time()
    try:
        res = cli.invoke(sid, JS_VERIFY, timeout_ms=120000)
        gerber_b64 = res.pop("gerberBase64", "")
        print(f"\nCompleted in {time.time() - t0:.2f}s:")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if gerber_b64:
            raw = base64.b64decode(gerber_b64)
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                names = zf.namelist()
            print(f"\nGerber ZIP verified ({len(raw)} bytes), {len(names)} files:")
            for n in names:
                print(f"  - {n}")
    finally:
        cli.close_all_opened()
        print("Closed and destroyed CLI session.")


if __name__ == "__main__":
    main()
