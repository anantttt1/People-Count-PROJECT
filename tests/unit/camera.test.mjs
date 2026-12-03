import test from 'node:test';
import assert from 'node:assert/strict';
import { describeCameraError, CameraError } from '../../public/js/camera.js';

const err = (name, message = '') => Object.assign(new Error(message), { name });

test('every kind of camera failure gets a clear title and a next step', () => {
  const cases = [
    [err('NotAllowedError'), 'denied', 'Camera access is blocked'],
    [err('PermissionDeniedError'), 'denied', 'Camera access is blocked'],
    [err('SecurityError'), 'denied', 'Camera access is blocked'],
    [err('NotFoundError'), 'none', 'No camera found'],
    [err('OverconstrainedError'), 'none', 'No camera found'],
    [err('NotReadableError'), 'busy', 'The camera is busy'],
    [err('AbortError'), 'busy', 'The camera is busy'],
    [err('NotSupportedError'), 'unsupported', 'Camera not supported here'],
    [new CameraError('insecure', 'x'), 'insecure', 'Camera needs a secure page'],
    [err('SomethingNew', 'something odd happened'), 'unknown', 'Could not start the camera'],
  ];
  for (const [e, code, title] of cases) {
    const d = describeCameraError(e);
    assert.equal(d.code, code, e.name);
    assert.equal(d.title, title, e.name);
    assert.ok(d.hint.length > 10);
  }
  assert.equal(describeCameraError(err('SomethingNew', 'something odd happened')).hint, 'something odd happened');
});
