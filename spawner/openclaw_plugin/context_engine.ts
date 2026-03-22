/**
 * ClawTowerContextEngine — OpenClaw ContextEngine plugin for ClawTower spawner.
 *
 * Bundled with the spawner because only the spawner operates at the agent spawn
 * layer. No other ClawTower component needs context engine control.
 *
 * Register in openclaw config:
 *   plugins:
 *     slots:
 *       contextEngine: clawtower
 */

import type { PluginAPI, Context, SubagentContext, TokenBudget, AssembledContext, Turn, Message } from "openclaw";

interface ClawTowerContextEngineConfig {
  legacyFallback?: boolean;
}

interface ContextPolicy {
  isolation: "full" | "task-only" | "inherit";
  skillsAllowlist?: string[];
  systemPromptOverride?: string | null;
  maxContextTokens?: number | null;
}

class ClawTowerContextEngine {
  private config: ClawTowerContextEngineConfig;

  constructor(config: ClawTowerContextEngineConfig) {
    this.config = config;
  }

  async bootstrap(): Promise<void> {
    // No external resources needed.
  }

  async ingest(message: Message): Promise<void> {
    // Delegate to default behavior — ingestion strategy unchanged.
  }

  async assemble(budget: TokenBudget): Promise<AssembledContext> {
    // Delegate to default sliding-window assembly for non-spawn turns.
    throw new Error("assemble() must be delegated to LegacyContextEngine — not overridden here.");
  }

  async compact(): Promise<void> {
    // Delegate to default compaction.
  }

  async afterTurn(turn: Turn): Promise<void> {
    // No post-turn hooks needed.
  }

  /**
   * prepareSubagentSpawn — enforce ContextPolicy on child session context.
   *
   * Reads contextPolicy from the parent context metadata (set by the spawner
   * adapter via the API payload). Applies isolation mode:
   *
   *   "full"      → child gets no messages from parent
   *   "task-only" → child gets only the immediate task node (current instruction)
   *   "inherit"   → falls back to legacy engine behavior (full parent context)
   */
  prepareSubagentSpawn(parentContext: Context): SubagentContext {
    const policy = parentContext.metadata?.contextPolicy as ContextPolicy | undefined;

    if (!policy || policy.isolation === "inherit") {
      // Legacy: pass everything through unchanged.
      return {
        messages: parentContext.messages ?? [],
        metadata: { parentSessionId: parentContext.sessionId },
      };
    }

    if (policy.isolation === "full") {
      return {
        messages: [],
        metadata: {
          parentSessionId: parentContext.sessionId,
          skillsAllowlist: policy.skillsAllowlist ?? [],
          systemPromptOverride: policy.systemPromptOverride ?? null,
        },
      };
    }

    // "task-only": pass only the current task node.
    const taskNode = (parentContext as any).currentTask;
    return {
      messages: taskNode ? [taskNode] : [],
      metadata: {
        parentSessionId: parentContext.sessionId,
        skillsAllowlist: policy.skillsAllowlist ?? [],
        systemPromptOverride: policy.systemPromptOverride ?? null,
      },
    };
  }

  onSubagentEnded(result: any): void {
    // No merge strategy needed — results flow through state-logger.
  }
}

export default function clawTowerContextPlugin(api: PluginAPI): void {
  api.registerContextEngine("clawtower", (config: ClawTowerContextEngineConfig) => {
    return new ClawTowerContextEngine(config);
  });
}
