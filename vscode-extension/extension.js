const vscode = require('vscode');
const { spawn } = require('child_process');
const path = require('path');

let output;

function activate(context) {
  output = vscode.window.createOutputChannel('Weave');
  context.subscriptions.push(output);
  context.subscriptions.push(vscode.commands.registerCommand('weave.run', () => run(false)));
  context.subscriptions.push(vscode.commands.registerCommand('weave.runApply', () => run(true)));
  context.subscriptions.push(vscode.commands.registerCommand('weave.runReceipt', () => runWithReceipt()));
  context.subscriptions.push(vscode.commands.registerCommand('weave.verifyReceipt', () => verifyReceipt()));
}

function viewerOrWarn() {
  const viewerPath = vscode.workspace.getConfiguration('weave').get('viewerPath');
  if (!viewerPath) {
    vscode.window.showErrorMessage(
      'Set "weave.viewerPath" in Settings to the compiled model-viewer executable (built with `cargo build --release`) first.'
    );
    return null;
  }
  return viewerPath;
}

function launch(viewerPath, args, cwd) {
  output.clear();
  output.show(true);
  output.appendLine(`$ ${viewerPath} ${args.join(' ')}`);
  output.appendLine('');
  const proc = spawn(viewerPath, args, { cwd });
  proc.stdout.on('data', (d) => output.append(d.toString()));
  proc.stderr.on('data', (d) => output.append(d.toString()));
  proc.on('error', (err) => output.appendLine(`failed to launch "${viewerPath}": ${err.message}`));
  proc.on('close', (code) => output.appendLine(`\n[exited with code ${code}]`));
}

function activeWeave() {
  const editor = vscode.window.activeTextEditor;
  if (!editor || editor.document.languageId !== 'weave') {
    vscode.window.showWarningMessage('Open a .weave file first.');
    return null;
  }
  return editor;
}

function withSavedEditor(editor, fn) {
  if (editor.document.isDirty) editor.document.save().then(fn);
  else fn();
}

function run(forceApply) {
  const editor = activeWeave();
  if (!editor) return;
  const viewerPath = viewerOrWarn();
  if (!viewerPath) return;
  const cfg = vscode.workspace.getConfiguration('weave');
  withSavedEditor(editor, () => {
    const scriptPath = editor.document.fileName;
    const args = ['--run', scriptPath];
    const modelPath = cfg.get('modelPath');
    if (modelPath) args.push('--model', modelPath);
    if (forceApply || cfg.get('apply')) args.push('--apply');
    launch(viewerPath, args, path.dirname(scriptPath));
  });
}

// Run, save the edited model to a NEW file, and write a receipt next to it.
async function runWithReceipt() {
  const editor = activeWeave();
  if (!editor) return;
  const viewerPath = viewerOrWarn();
  if (!viewerPath) return;
  const cfg = vscode.workspace.getConfiguration('weave');
  const scriptPath = editor.document.fileName;
  const dir = path.dirname(scriptPath);
  const target = await vscode.window.showSaveDialog({
    defaultUri: vscode.Uri.file(path.join(dir, 'edited.safetensors')),
    title: 'Save the edited model as (the original is kept so the edit can be replayed)',
  });
  if (!target) return;
  const outFile = target.fsPath;
  const receiptFile = outFile + '.weave-receipt.json';
  withSavedEditor(editor, () => {
    const args = ['--run', scriptPath, '--apply', '--out', outFile, '--receipt', receiptFile];
    const modelPath = cfg.get('modelPath');
    if (modelPath) args.push('--model', modelPath);
    launch(viewerPath, args, dir);
  });
}

// Replay a receipt against the original input(s) and check the output is identical.
async function verifyReceipt() {
  const viewerPath = viewerOrWarn();
  if (!viewerPath) return;
  const picked = await vscode.window.showOpenDialog({
    canSelectMany: false,
    filters: { 'Weave receipt': ['json'] },
    title: 'Choose a .weave-receipt.json to verify',
  });
  if (!picked || picked.length === 0) return;
  const receiptFile = picked[0].fsPath;
  const args = ['--verify', receiptFile];
  const sibling = receiptFile.replace(/\.weave-receipt\.json$/, '');
  if (sibling !== receiptFile) args.push('--output', sibling);
  // paths inside a receipt are relative to where the script ran; assume that is the receipt's folder
  launch(viewerPath, args, path.dirname(receiptFile));
}

function deactivate() {}

module.exports = { activate, deactivate };
