// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const context = {localStorage: {getItem: () => null}, window: {t: k => k}, console};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'), context);
(async () => {
    const app = context.dashboard();
    const modal = fs.readFileSync(path.join(__dirname, '../omlx_web/templates/dashboard/_modal_model_settings.html'), 'utf8');
    assert.doesNotMatch(modal, /modelSettings\.lora_adapter|ms-adapter/);
    assert.match(modal, /_adapter_base_picker\.html/);
    const payload = app.buildModelSettingsPayload({...app.modelSettings, ctKwargEntries: [], lora_adapter: '/m/gone'});
    assert.equal('lora_adapter' in payload, false);
})().catch(error => { console.error(error); process.exitCode = 1; });
