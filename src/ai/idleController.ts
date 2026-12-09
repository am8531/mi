import { worldStore } from '../store/worldStore';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { actionRunner } from './actionRunner';

/**
 * Lifecycle bridge that binds Mi's Embodied MoE Brain and Hybrid Offline Cortex
 * runtimes to ActionRunner and WorldStore, running 100% natively in the browser with 0 LLM calls.
 */
class IdleController {
  public start(): void {
    if (typeof window === 'undefined') return;
    worldStore.onUserWorldAction = (kind, detail) => {
      miBrainRuntime.recordUserWorldAction(kind, detail);
    };
    miBrainRuntime.bindRunner(
      (resp) => actionRunner.runBrainBeat(resp),
      () => actionRunner.isBusy(),
    );
    miCortexRuntime.bindRunner(
      (resp) => actionRunner.runBrainBeat(resp),
      () => actionRunner.isBusy(),
    );
    void miBrainRuntime.start();
    void miCortexRuntime.start();
  }

  public stop(): void {
    worldStore.onUserWorldAction = null;
    miBrainRuntime.stop();
  }
}

export const idleController = new IdleController();
