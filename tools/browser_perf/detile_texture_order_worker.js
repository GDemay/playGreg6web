'use strict';
// Synthetic zero/game-free traffic through the default production worker initialization.
importScripts('./staging_pool.js', './wgpu_worker.js');

self.onmessage = async () => {
  const result = { cases: [] };
  try {
    const { createWgpuWorkerHandler, OPCODES, TEXTURE_FORMAT, TEXTURE_USAGE, TEXTURE_DIMENSION } = PlayGta6Wgpu;
    function packet(opcode, size, fill) {
      const bytes = new Uint8Array(8 + size);
      const view = new DataView(bytes.buffer);
      view.setUint16(0, opcode, true);
      view.setUint32(4, size, true);
      if (fill) fill(view, 8);
      return bytes;
    }
    function create(id, width, height) {
      return packet(OPCODES.CREATE_TEXTURE, 32, (view, offset) => {
        [id, width, height, 1, 1, TEXTURE_FORMAT.RGBA8_UNORM,
          TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST, TEXTURE_DIMENSION.DIM_2D]
          .forEach((n, i) => view.setUint32(offset + 4 * i, n, true));
      });
    }
    function write(id, width, height, pitch, value, x = 0) {
      return packet(OPCODES.WRITE_TEXTURE, 48 + pitch * height, (view, offset) => {
        [id, 0, x, 0, 0, width, height, 1, pitch, height, pitch * height, 0]
          .forEach((n, i) => view.setUint32(offset + 4 * i, n, true));
        new Uint8Array(view.buffer, offset + 48, pitch * height).fill(value);
      });
    }

    const messages = [];
    const handler = createWgpuWorkerHandler({ postMessage: message => messages.push(message) });
    await handler.handleMessage({
      init: true, canvas: new OffscreenCanvas(64, 4), width: 64, height: 4,
      enableSwapchain: false, enableStagingPool: true,
      stagingPoolOptions: { mode: 'writeBuffer', chunkSize: 65536 }, requireNonBlackFrame: false,
    });
    const processor = handler.processor;
    if (!processor) throw new Error(`Worker init failed: ${JSON.stringify(messages)}`);
    const device = processor.device;
    let lost = false;
    const uncaptured = [];
    device.lost.then(() => { lost = true; });
    device.addEventListener('uncapturederror', event => {
      uncaptured.push(event.error?.message || String(event.error));
    });
    device.pushErrorScope('internal');
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    const extensions = [processor.extension?.constructor.name, processor.extension?.next?.constructor.name];
    if (extensions.join(',') !== 'TexturePackets,RenderStatePackets') throw new Error('Packet extensions absent');

    for (const bytes of [create(71, 4, 4), create(72, 64, 4), create(73, 64, 4), write(71, 4, 4, 16, 13)]) {
      await handler.handleMessage({ cmdBuffer: bytes.buffer });
    }
    if (!processor._pendingEncoder || !processor._hasPendingUploadCommands) throw new Error('Initial staging not used');
    await handler.handleMessage({
      type: 'write-tiled-texture', id: 'detile', textureId: 72,
      tiledBytes: new Uint8Array(65536).fill(11), layout: { swizzleMode: 9 },
    });
    const detile = messages.find(message => message.id === 'detile');
    if (!detile?.ok || !detile.usedGpu || !processor._hasPendingGpuDetile) {
      throw new Error(`GPU detile was not pending: ${JSON.stringify(detile)}`);
    }

    // A direct upload to a different texture must not flush; a partial upload
    // to the detile destination must follow the pending detile in queue order.
    await handler.handleMessage({ cmdBuffer: write(73, 64, 4, 256, 33).buffer });
    const pendingAfterUnrelated = processor._hasPendingUploadCommands;
    await handler.handleMessage({ cmdBuffer: write(72, 32, 4, 256, 22, 16).buffer });
    const pendingAfterDirect = processor._hasPendingUploadCommands;
    processor._flushPendingUploads(true);

    const out = device.createBuffer({ size: 3072, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    for (const [id, offset, width] of [[72, 0, 64], [73, 1024, 64], [71, 2048, 4]]) {
      encoder.copyTextureToBuffer({ texture: processor.textures.get(id) }, { buffer: out, offset, bytesPerRow: 256 }, [width, 4, 1]);
    }
    device.queue.submit([encoder.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const got = new Uint8Array(out.getMappedRange());
    let mismatches = 0;
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 64; x++) {
        for (let b = 0; b < 4; b++) {
          if (got[y * 256 + x * 4 + b] !== (x >= 16 && x < 48 ? 22 : 11)) mismatches++;
        }
      }
    }
    for (let i = 1024; i < 2048; i++) if (got[i] !== 33) mismatches++;
    for (let y = 0; y < 4; y++) for (let i = 0; i < 16; i++) if (got[2048 + y * 256 + i] !== 13) mismatches++;
    const workerErrors = messages.filter(message => message.error);
    if (workerErrors.length) throw new Error(`Worker errors: ${JSON.stringify(workerErrors)}`);
    result.cases.push({
      mismatches, actualOutside: got[0], actualInside: got[64], expectedOutside: 11, expectedInside: 22,
      detile, pendingAfterUnrelated, pendingAfterDirect, extensions,
    });
    out.unmap();
    out.destroy();
    result.validation = String(await device.popErrorScope() || '');
    result.outOfMemory = String(await device.popErrorScope() || '');
    result.internal = String(await device.popErrorScope() || '');
    await device.queue.onSubmittedWorkDone();
    // Allow uncaptured-error events already queued by the GPU implementation to run.
    await new Promise(resolve => setTimeout(resolve, 0));
    result.uncaptured = uncaptured;
    result.lost = lost;
    processor.destroy();
    device.destroy();
  } catch (error) {
    result.exception = String(error.stack || error);
  }
  self.postMessage(result);
};
