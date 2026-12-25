// Decode only the meshopt layout used by static HD exports.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';

const input = fs.readFileSync(process.argv[2]);
assert.equal(input.toString('ascii', 0, 4), 'glTF');
assert.equal(input.readUInt32LE(4), 2);
assert.equal(input.readUInt32LE(8), input.length);
const end = 20 + input.readUInt32LE(12);
assert.equal(input.toString('ascii', end + 4, end + 8), 'BIN\0');
const doc = JSON.parse(input.subarray(20, end));
assert.equal(doc.meshes.length, 1);
assert.equal(doc.meshes[0].primitives.length, 1);
assert.equal(doc.nodes.length, 1);
assert.deepEqual(Object.keys(doc.nodes[0]).filter(k => k !== 'name'), ['mesh']);
assert.equal(doc.nodes[0].mesh, 0);
const prim = doc.meshes[0].primitives[0];
assert.equal(prim.mode ?? 4, 4);
assert.ok(!prim.targets && !doc.animations && !doc.skins);
assert.ok(doc.buffers.every(b => !b.uri));
assert.ok(doc.images.every(i => !i.uri));
assert.ok(doc.buffers[1].byteLength <= 512 * 1024 * 1024);
assert.equal(prim.material, 0);
assert.equal(doc.materials.length, 1);
const mat = doc.materials[0];
assert.ok(!mat.emissiveTexture && !mat.extensions && !mat.occlusionTexture);
assert.equal(mat.alphaMode ?? 'OPAQUE', 'OPAQUE');
assert.deepEqual(mat.emissiveFactor ?? [0,0,0], [0,0,0]);
const pbr = mat.pbrMetallicRoughness;
assert.deepEqual(pbr.baseColorFactor ?? [1,1,1,1], [1,1,1,1]);
assert.equal(pbr.metallicFactor ?? 1, 1);
assert.equal(pbr.roughnessFactor ?? 1, 1);
assert.equal(mat.normalTexture.scale ?? 1, 1);
const slots = [pbr.baseColorTexture, pbr.metallicRoughnessTexture, mat.normalTexture];
for (const slot of slots) {
    assert.ok(!slot.extensions && !slot.texCoord);
    const image = doc.images[doc.textures[slot.index].source];
    assert.equal(doc.bufferViews[image.bufferView].buffer, 0);
}
const attrs = prim.attributes;
assert.deepEqual(Object.keys(attrs).sort(), ['NORMAL','POSITION','TANGENT','TEXCOORD_0']);
const output = Buffer.alloc(doc.buffers[1].byteLength);
await MeshoptDecoder.ready;
const positions = doc.accessors[attrs.POSITION];
for (const [id, type, component, stride] of [
    [attrs.POSITION,'VEC3',5126,12], [attrs.NORMAL,'VEC3',5120,4],
    [attrs.TANGENT,'VEC4',5120,4], [attrs.TEXCOORD_0,'VEC2',5126,8],
    [prim.indices,'SCALAR',5125,4]
]) {
    const a = doc.accessors[id];
    assert.ok(!a.sparse && !a.byteOffset && a.componentType === component && a.type === type);
    assert.equal(Boolean(a.normalized), component === 5120);
    const view = doc.bufferViews[a.bufferView];
    const ext = view.extensions?.EXT_meshopt_compression;
    assert.ok(ext && view.buffer === 1 && ext.buffer === 0, 'Expected Tripo EXT_meshopt_compression');
    assert.equal(ext.mode, id === prim.indices ? 'TRIANGLES' : 'ATTRIBUTES');
    assert.equal(ext.byteStride, stride);
    assert.equal(ext.count, a.count);
    assert.equal(view.byteLength, a.count * stride);
    if (id !== prim.indices) assert.equal(a.count, positions.count);
    const start = end + 8 + (ext.byteOffset ?? 0);
    const offset = view.byteOffset ?? 0;
    assert.ok(start >= end + 8 && start + ext.byteLength <= input.length);
    assert.ok(offset >= 0 && offset + view.byteLength <= output.length);
    MeshoptDecoder.decodeGltfBuffer(output.subarray(offset, offset + view.byteLength),
        a.count, stride, input.subarray(start, start + ext.byteLength), ext.mode, ext.filter);
}
fs.writeFileSync('decoded.bin', output);
fs.writeFileSync('layout.json', JSON.stringify(doc));
