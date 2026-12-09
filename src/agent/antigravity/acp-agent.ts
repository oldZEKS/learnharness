import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Agent, AgentEvent, AgentMessage, AgentToolResult } from "@earendil-works/pi-agent-core";
import type { Api, AssistantMessage, JsonObject, Model, StopReason, ToolCall, ToolResultMessage } from "@earendil-works/pi-ai";

import packageMetadata from "../../../package.json" with { type: "json" };
import { externalCliEnv } from "../../core/auth-env.ts";
import { toLlmMessages, type LhMessage } from "../../core/native-messages.ts";
import { QUESTION_TOOLS } from "../../core/pending.ts";
import { AcpClient, type AcpContentBlock, type AcpPromptResult, type AcpSessionUpdate } from "./acp-client.ts";
import { getAntigravityBinary } from "./binary.ts";
import { AntigravityError } from "./constants.ts";
import { ACP_MCP_SERVER_NAME, createDirectMcpServer, type DirectMcpServer } from "./mcp-server.ts";
import { toAcpModelId } from "./provider.ts";
import { ensureNonEmptyAcpPrompt, hasAcpPromptContent, toAcpPromptBlocks } from "./transcript.ts";

export type RunAcpBinaryOptions = { cwd: string; env: NodeJS.ProcessEnv };
export type RunAcpBinary = (args: string[], options: RunAcpBinaryOptions) => ChildProcessWithoutNullStreams | null;

const SESSION_IDLE_MS = 60 * 60_000;

export interface PersistedAcpSessionRecord {
	sessionId: string;
	syncedMessageCount: number;
	lastSyncedMessageId?: string;
	systemPrompt?: string;
	toolSignature?: string;
	updatedAt: string;
}

export interface AcpSessionStore {
	get(chatId: string): PersistedAcpSessionRecord | null;
	set(chatId: string, record: PersistedAcpSessionRecord): void;
	delete(chatId: string): void;
}

const STOP_REASONS: Record<string, StopReason> = {
	end_turn: "stop",
	stop_sequence: "stop",
	max_tokens: "length",
	max_turn_requests: "length",
	refusal: "error",
	cancelled: "aborted",
};

function defaultRunAcp(args: string[], options: RunAcpBinaryOptions): ChildProcessWithoutNullStreams | null {
	const binary = getAntigravityBinary();
	if (!binary) return null;
	return spawn(binary, args, {
		cwd: options.cwd,
		env: options.env,
		stdio: ["pipe", "pipe", "pipe"],
		windowsHide: true,
	});
}

function createAssistantSnapshot(model: Model<Api>): AssistantMessage & Pick<LhMessage, "cliContextWindow"> {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "pending",
		timestamp: Date.now(),
	};
}

/**
 * Scope ACP permission requests to LearnHarness's own MCP server tools so
 * `agy acp` stays focused on tutoring tools and declines unintended built-in
 * shell/filesystem actions.
 */
/**
 * Convert LearnHarness agent messages (including custom markers like
 * `subagent-steer`, `probe-handoff`, `practice-thinking`, and compaction cuts)
 * into ACP prompt blocks via the single model-facing projection (`toLlmMessages`).
 */
export function buildAcpPromptBlocks(messages: readonly AgentMessage[]): AcpContentBlock[] {
	const llmMessages = toLlmMessages(messages).filter(
		(message) => (message as { role?: string }).role !== "system",
	);
	return toAcpPromptBlocks(llmMessages);
}

export function isLearnHarnessPermissionRequest(params: Record<string, unknown>): boolean {
	const toolCall = params.toolCall as { name?: unknown; title?: unknown } | undefined;
	const name = typeof toolCall?.name === "string" ? toolCall.name : "";
	const title = typeof toolCall?.title === "string" ? toolCall.title : "";
	const prefix = `mcp_${ACP_MCP_SERVER_NAME}_`;
	return name.startsWith(prefix) || title.includes(prefix);
}

function messageIdAt(messages: readonly AgentMessage[], index: number): string | undefined {
	if (index < 0 || index >= messages.length) return undefined;
	const id = (messages[index] as { id?: unknown } | undefined)?.id;
	return typeof id === "string" && id.length > 0 ? id : undefined;
}

/**
 * `agy acp`'s final `session/prompt` result.usage reports the cumulative sum of
 * tokens across every internal tool-loop step in that turn, whereas
 * `usage_update.used` reports the true single-step context occupancy.
 * Scale the persisted `assistant.usage` to `contextUsed` so LearnHarness's
 * context meter and compaction trigger measure real context, while preserving
 * the raw cumulative totals for `onUsage` turn logs.
 */
export function normalizeAcpContextUsage(
	rawUsage: AcpPromptResult["usage"] | undefined,
	contextUsed: number | undefined,
	toolCallCount: number,
): { contextUsage: AssistantMessage["usage"]; rawUsage: AssistantMessage["usage"] } | null {
	const zeroCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };
	const rawInput = rawUsage?.inputTokens ?? 0;
	const rawOutput = (rawUsage?.outputTokens ?? 0) + (rawUsage?.thoughtTokens ?? 0);
	const rawCacheRead = rawUsage?.cachedReadTokens ?? 0;
	const rawCacheWrite = rawUsage?.cachedWriteTokens ?? 0;
	const rawSum = rawInput + rawOutput + rawCacheRead + rawCacheWrite;
	const rawTotal = rawUsage?.totalTokens ?? rawSum;
	const rawUsageObj: AssistantMessage["usage"] = {
		input: rawInput,
		output: rawOutput,
		cacheRead: rawCacheRead,
		cacheWrite: rawCacheWrite,
		totalTokens: rawTotal,
		cost: { ...zeroCost },
	};

	const scaleUsageTo = (target: number): AssistantMessage["usage"] => {
		const scale = target / rawSum;
		const output = Math.min(target, Math.round(rawOutput * scale));
		const cacheRead = Math.min(target - output, Math.round(rawCacheRead * scale));
		const cacheWrite = Math.min(target - output - cacheRead, Math.round(rawCacheWrite * scale));
		const input = Math.max(0, target - output - cacheRead - cacheWrite);
		return {
			input,
			output,
			cacheRead,
			cacheWrite,
			totalTokens: target,
			cost: { ...zeroCost },
		};
	};

	if (typeof contextUsed === "number" && Number.isSafeInteger(contextUsed) && contextUsed > 0) {
		if (rawSum === 0) {
			const contextUsage: AssistantMessage["usage"] = {
				input: contextUsed,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: contextUsed,
				cost: { ...zeroCost },
			};
			return { contextUsage, rawUsage: contextUsage };
		}
		if (rawSum > contextUsed || rawTotal > contextUsed) {
			return { contextUsage: scaleUsageTo(contextUsed), rawUsage: rawUsageObj };
		}
		return {
			contextUsage: { ...rawUsageObj, totalTokens: rawSum },
			rawUsage: rawUsageObj,
		};
	}

	if (rawSum > 0 && toolCallCount > 0) {
		const approx = Math.max(1, Math.round(rawSum / (toolCallCount + 1)));
		return { contextUsage: scaleUsageTo(approx), rawUsage: rawUsageObj };
	}

	if (rawSum > 0) {
		return {
			contextUsage: { ...rawUsageObj, totalTokens: rawSum },
			rawUsage: rawUsageObj,
		};
	}

	return null;
}

interface LiveAcpChatSession {
	chatId: string;
	client: AcpClient;
	sessionId: string;
	mcpServer: DirectMcpServer | null;
	tempDir: string;
	acpModelId: string;
	systemPrompt: string;
	toolSignature: string;
	syncedMessageCount: number;
	lastSyncedMessageId?: string;
	latestContextWindow: number | undefined;
	idleTimer: ReturnType<typeof setTimeout> | null;
	cleanup: () => Promise<void>;
}

const LIVE_SESSIONS_KEY = Symbol.for("lh.antigravity.live-acp-sessions");
const KNOWN_SESSIONS_KEY = Symbol.for("lh.antigravity.known-acp-sessions");
const globalSessions = globalThis as typeof globalThis & {
	[LIVE_SESSIONS_KEY]?: Map<string, LiveAcpChatSession>;
	[KNOWN_SESSIONS_KEY]?: Map<string, PersistedAcpSessionRecord>;
};
const liveChatSessions: Map<string, LiveAcpChatSession> = globalSessions[LIVE_SESSIONS_KEY]
	?? (globalSessions[LIVE_SESSIONS_KEY] = new Map<string, LiveAcpChatSession>());
const knownChatSessions: Map<string, PersistedAcpSessionRecord> = globalSessions[KNOWN_SESSIONS_KEY]
	?? (globalSessions[KNOWN_SESSIONS_KEY] = new Map<string, PersistedAcpSessionRecord>());

function clearSessionIdleTimer(session: LiveAcpChatSession): void {
	if (session.idleTimer) {
		clearTimeout(session.idleTimer);
		session.idleTimer = null;
	}
}

function scheduleSessionIdleExpiry(session: LiveAcpChatSession, idleMs = SESSION_IDLE_MS): void {
	clearSessionIdleTimer(session);
	session.idleTimer = setTimeout(() => {
		if (liveChatSessions.get(session.chatId) === session) {
			liveChatSessions.delete(session.chatId);
		}
		void session.cleanup();
	}, idleMs);
	session.idleTimer.unref?.();
}

export async function closeLiveAcpSession(chatId: string): Promise<void> {
	knownChatSessions.delete(chatId);
	const session = liveChatSessions.get(chatId);
	if (!session) return;
	liveChatSessions.delete(chatId);
	await session.cleanup();
}

export interface AcpFrontendOptions {
	/** When provided, keeps one persistent `agy acp` session alive across turns for this chat. */
	chatId?: string;
	sessionStore?: AcpSessionStore;
	idleMs?: number;
	onUsage?: (usage: AssistantMessage["usage"], model: string) => void;
	runAcp?: RunAcpBinary;
}

/**
 * True ACP Frontend Adapter for LearnHarness.
 *
 * Lets the unmodified `agy acp` binary own the entire agent loop end-to-end.
 * LearnHarness acts purely as:
 *   1. An ACP frontend rendering `session/update` events onto the UI stream
 *   2. A standard MCP server (`createDirectMcpServer`) executing LearnHarness's
 *      domain tools directly and returning results immediately to `agy`.
 *
 * When `chatId` is supplied, the ACP session stays warm across follow-up turns
 * (15-minute idle expiry) so subsequent turns skip cold start and keep prompt
 * caching hot.
 */
export function createAcpFrontendAgent(
	base: Agent,
	onUsageOrOpts?: ((usage: AssistantMessage["usage"], model: string) => void) | AcpFrontendOptions,
	runAcpArg?: RunAcpBinary,
): Agent {
	const opts: AcpFrontendOptions = typeof onUsageOrOpts === "function"
		? { onUsage: onUsageOrOpts, runAcp: runAcpArg }
		: (onUsageOrOpts ?? {});
	const onUsage = opts.onUsage;
	const runAcp = opts.runAcp ?? defaultRunAcp;
	const chatId = opts.chatId;
	const sessionStore = opts.sessionStore;
	const idleMs = opts.idleMs ?? SESSION_IDLE_MS;

	const readPersistedSession = (): PersistedAcpSessionRecord | null => {
		if (!chatId) return null;
		return sessionStore?.get(chatId) ?? knownChatSessions.get(chatId) ?? null;
	};
	const savePersistedSession = (record: PersistedAcpSessionRecord): void => {
		if (!chatId) return;
		knownChatSessions.set(chatId, record);
		sessionStore?.set(chatId, record);
	};
	const clearPersistedSession = (): void => {
		if (!chatId) return;
		knownChatSessions.delete(chatId);
		sessionStore?.delete(chatId);
	};

	const listeners = new Set<(event: AgentEvent) => void>();
	let aborted = false;
	let activeClient: AcpClient | null = null;
	let activeSessionId: string | null = null;

	const emit = (event: AgentEvent) => {
		for (const listener of listeners) listener(event);
	};

	const proxy = new Proxy(base, {
		get(target, prop, receiver) {
			if (prop === "subscribe") {
				return (listener: (event: AgentEvent) => void) => {
					listeners.add(listener);
					return () => listeners.delete(listener);
				};
			}

			if (prop === "abort") {
				return () => {
					aborted = true;
					if (activeClient && activeSessionId) {
						activeClient.notify("session/cancel", { sessionId: activeSessionId });
					}
					activeClient?.close();
				};
			}

			if (prop === "prompt") {
				return async (input: string | AgentMessage | AgentMessage[]) => {
					const toAdd: AgentMessage[] = typeof input === "string"
						? [{ role: "user", content: input, timestamp: Date.now() } as AgentMessage]
						: Array.isArray(input)
							? input
							: [input];
					target.state.messages.push(...toAdd);
					await (proxy as Agent).continue();
				};
			}

			if (prop === "continue") {
				return async () => {
					aborted = false;
					const state = target.state;
					const model = state.model as Model<Api>;
					const acpModelId = toAcpModelId(model.id, state.thinkingLevel === "off" ? undefined : state.thinkingLevel);
					const tools = state.tools ?? [];
					const toolSignature = tools.map((t) => t.name).sort().join(",");
					const systemPrompt = state.systemPrompt ?? "";
					const initialCount = state.messages.length;

					let currentAssistant: (AssistantMessage & Pick<LhMessage, "cliContextWindow">) | null = null;
					let thinkingIndex: number | null = null;
					let textIndex: number | null = null;
					let latestContextWindow: number | undefined;
					let latestContextUsed: number | undefined;
					let toolCallCount = 0;
					let stoppedForQuestion = false;
					let unsubscribeUpdate: (() => void) | null = null;
					let liveSession: LiveAcpChatSession | null = null;
					let promptBlocks: AcpContentBlock[] | null = null;
					let resumeTarget: PersistedAcpSessionRecord | null = null;

					const ensureAssistantMessage = (): AssistantMessage & Pick<LhMessage, "cliContextWindow"> => {
						if (!currentAssistant) {
							currentAssistant = createAssistantSnapshot(model);
							if (latestContextWindow !== undefined) {
								currentAssistant.cliContextWindow = latestContextWindow;
							}
							thinkingIndex = null;
							textIndex = null;
							emit({ type: "message_start", message: currentAssistant });
						}
						return currentAssistant;
					};

					const flushAssistantMessage = (reason: StopReason, usage?: AcpPromptResult["usage"], errorMessage?: string) => {
						if (!currentAssistant) return;
						currentAssistant.stopReason = reason;
						if (errorMessage) currentAssistant.errorMessage = errorMessage;
						if (latestContextWindow !== undefined) {
							currentAssistant.cliContextWindow = latestContextWindow;
						}
						const normalized = normalizeAcpContextUsage(usage, latestContextUsed, toolCallCount);
						if (normalized) {
							currentAssistant.usage = normalized.contextUsage;
							if (usage) {
								onUsage?.(normalized.rawUsage, `${model.provider}:${model.id}`);
							}
						}
						const settled = currentAssistant;
						currentAssistant = null;
						thinkingIndex = null;
						textIndex = null;
						state.messages.push(settled as AgentMessage);
						emit({ type: "message_end", message: settled });
					};

					const mcpCallbacks = {
						onToolStart: (toolCallId: string, toolName: string, args: JsonObject) => {
							if (stoppedForQuestion) return;
							toolCallCount++;
							const msg = ensureAssistantMessage();
							const call: ToolCall = {
								type: "toolCall",
								id: toolCallId,
								name: toolName,
								arguments: args,
							};
							msg.content.push(call);
							emit({ type: "message_update", message: msg, assistantMessageEvent: { type: "toolcall_end", contentIndex: msg.content.length - 1, toolCall: call, partial: msg } });
							flushAssistantMessage("toolUse");
							emit({ type: "tool_execution_start", toolCallId, toolName, args });
						},
						onToolEnd: (toolCallId: string, toolName: string, result: AgentToolResult<unknown>, isError: boolean) => {
							if (stoppedForQuestion) return;
							emit({ type: "tool_execution_end", toolCallId, toolName, result, isError });
							const isQuestionPose = !isError && ((QUESTION_TOOLS as readonly string[]).includes(toolName) || toolName === "problem");
							if (isQuestionPose) {
								stoppedForQuestion = true;
								if (activeClient && activeSessionId) {
									activeClient.notify("session/cancel", { sessionId: activeSessionId });
								}
								return;
							}
							const toolResultMsg: ToolResultMessage = {
								role: "toolResult",
								toolCallId,
								toolName,
								content: result.content,
								details: result.details as ToolResultMessage["details"],
								isError,
								timestamp: Date.now(),
							};
							state.messages.push(toolResultMsg as AgentMessage);
							emit({ type: "message_start", message: toolResultMsg });
							emit({ type: "message_end", message: toolResultMsg });
						},
					};

					emit({ type: "agent_start" });
					emit({ type: "turn_start" });

					let shouldKeepAlive = false;

					try {
						// 1. Reuse a warm persistent ACP session for this chat if compatible.
						if (chatId) {
							const existing = liveChatSessions.get(chatId);
							if (existing) {
								const deltaMessages = initialCount > existing.syncedMessageCount
									? state.messages.slice(existing.syncedMessageCount)
									: [];
								const hasCompaction = deltaMessages.some(
									(m) => (m as { role?: string; customType?: string }).role === "custom"
										&& (m as { customType?: string }).customType === "compaction",
								);
								const deltaBlocks = deltaMessages.length > 0 && !hasCompaction
									? buildAcpPromptBlocks(deltaMessages)
									: [];
								const prefixMatches = initialCount > existing.syncedMessageCount
									&& (!existing.lastSyncedMessageId || messageIdAt(state.messages, existing.syncedMessageCount - 1) === existing.lastSyncedMessageId);
								const compatible = !existing.client.isClosed
									&& existing.systemPrompt === systemPrompt
									&& existing.toolSignature === toolSignature
									&& prefixMatches
									&& !hasCompaction
									&& hasAcpPromptContent(deltaBlocks);
								if (compatible) {
									clearSessionIdleTimer(existing);
									liveSession = existing;
									promptBlocks = deltaBlocks;
									latestContextWindow = existing.latestContextWindow;
									existing.mcpServer?.updateHandlers(tools, mcpCallbacks);
								} else {
									if (hasCompaction) {
										clearPersistedSession();
										resumeTarget = null;
									} else {
										resumeTarget = readPersistedSession() ?? {
											sessionId: existing.sessionId,
											syncedMessageCount: existing.syncedMessageCount,
											lastSyncedMessageId: existing.lastSyncedMessageId,
											systemPrompt: existing.systemPrompt,
											toolSignature: existing.toolSignature,
											updatedAt: new Date().toISOString(),
										};
									}
									liveChatSessions.delete(chatId);
									await existing.cleanup();
								}
							}
						}

						// 2. Otherwise spin up `agy acp --stdio --sandbox`, resuming the same sessionId when available.
						if (!liveSession) {
							const tempDir = await mkdtemp(join(tmpdir(), "lh-agy-acp-"));
							let mcpServer: DirectMcpServer | null = null;
							let client: AcpClient | null = null;
							let sessionRef: LiveAcpChatSession | null = null;
							let cleaned = false;

							const cleanup = async () => {
								if (cleaned) return;
								cleaned = true;
								if (sessionRef) clearSessionIdleTimer(sessionRef);
								if (chatId && sessionRef && liveChatSessions.get(chatId) === sessionRef) {
									liveChatSessions.delete(chatId);
								}
								client?.close();
								if (mcpServer) await mcpServer.close().catch(() => {});
								await rm(tempDir, { recursive: true, force: true }).catch(() => {});
							};

							try {
								if (tools.length > 0) {
									mcpServer = await createDirectMcpServer(tools, mcpCallbacks);
								}

								const child = runAcp(
									[
										"acp",
										"--stdio",
										"--include-default-customizations=false",
										"--sandbox",
									],
									{ cwd: tempDir, env: externalCliEnv() },
								);
								if (!child) {
									throw new Error(AntigravityError.NotInstalled);
								}

								client = new AcpClient(child, isLearnHarnessPermissionRequest);

								await client.request("initialize", {
									protocolVersion: 1,
									clientCapabilities: {},
									clientInfo: { name: packageMetadata.name, version: packageMetadata.version },
								});

								const baseSessionParams: Record<string, unknown> = {
									cwd: tempDir,
									mcpServers: mcpServer ? [mcpServer.mcpServer] : [],
								};
								if (systemPrompt) {
									baseSessionParams._meta = {
										antigravity: {
											systemPrompt: { append: systemPrompt },
										},
									};
								}

								let sessionId: string | null = null;
								const persisted = resumeTarget ?? readPersistedSession();
								const hasCompactionAfterSync = !!persisted
									&& persisted.syncedMessageCount > 0
									&& state.messages.slice(persisted.syncedMessageCount).some(
										(m) => (m as { role?: string; customType?: string }).role === "custom"
											&& (m as { customType?: string }).customType === "compaction",
									);
								if (hasCompactionAfterSync) {
									clearPersistedSession();
								}
								if (persisted && !hasCompactionAfterSync) {
									try {
										const resumed = await client.request<{
											sessionId?: string;
											models?: { currentModelId?: string };
										}>("session/resume", {
											...baseSessionParams,
											sessionId: persisted.sessionId,
										});
										sessionId = resumed?.sessionId || persisted.sessionId;
										if (resumed?.models?.currentModelId !== acpModelId) {
											await client.request("session/set_model", {
												sessionId,
												modelId: acpModelId,
											});
										}

										const prefixMatches = persisted.syncedMessageCount > 0
											&& initialCount > persisted.syncedMessageCount
											&& (!persisted.lastSyncedMessageId || messageIdAt(state.messages, persisted.syncedMessageCount - 1) === persisted.lastSyncedMessageId);

										let resumeMessages: readonly AgentMessage[];
										let historyEditedNote = false;
										if (prefixMatches) {
											resumeMessages = state.messages.slice(persisted.syncedMessageCount);
										} else if (persisted.syncedMessageCount > 0) {
											historyEditedNote = !prefixMatches;
											const lastAssistantIdx = state.messages.findLastIndex((m) => (m as { role?: string }).role === "assistant");
											const trailing = lastAssistantIdx >= 0 ? state.messages.slice(lastAssistantIdx + 1) : state.messages.slice(-1);
											resumeMessages = trailing.length > 0 ? trailing : state.messages.slice(-1);
										} else {
											resumeMessages = state.messages;
										}

										const blocks: AcpContentBlock[] = [];
										if (persisted.systemPrompt && persisted.systemPrompt !== systemPrompt && systemPrompt) {
											blocks.push({
												type: "text",
												text: `[Session phase update — follow these updated instructions for the rest of this session:]\n\n${systemPrompt}`,
											});
										}
										if (historyEditedNote) {
											blocks.push({
												type: "text",
												text: "[Transcript updated — respond to the latest input below:]",
											});
										}
										let deltaBlocks = buildAcpPromptBlocks(resumeMessages);
										if (!hasAcpPromptContent(deltaBlocks)) {
											deltaBlocks = buildAcpPromptBlocks(state.messages.slice(-1));
										}
										blocks.push(...deltaBlocks);
										promptBlocks = ensureNonEmptyAcpPrompt(blocks);

										liveSession = {
											chatId: chatId ?? "",
											client,
											sessionId,
											mcpServer,
											tempDir,
											acpModelId,
											systemPrompt,
											toolSignature,
											syncedMessageCount: persisted.syncedMessageCount,
											lastSyncedMessageId: persisted.lastSyncedMessageId,
											latestContextWindow: undefined,
											idleTimer: null,
											cleanup,
										};
										sessionRef = liveSession;
									} catch (resumeErr) {
										console.warn("agy session/resume failed, starting fresh session:", resumeErr);
										sessionId = null;
										clearPersistedSession();
									}
								}

								if (!liveSession) {
									const created = await client.request<{
										sessionId: string;
										models?: { currentModelId?: string };
									}>("session/new", baseSessionParams);

									// Skip redundant session/set_model if session/new already started on acpModelId.
									if (created.models?.currentModelId !== acpModelId) {
										await client.request("session/set_model", {
											sessionId: created.sessionId,
											modelId: acpModelId,
										});
									}

									promptBlocks = null;
									liveSession = {
										chatId: chatId ?? "",
										client,
										sessionId: created.sessionId,
										mcpServer,
										tempDir,
										acpModelId,
										systemPrompt,
										toolSignature,
										syncedMessageCount: 0,
										lastSyncedMessageId: undefined,
										latestContextWindow: undefined,
										idleTimer: null,
										cleanup,
									};
									sessionRef = liveSession;
									savePersistedSession({
										sessionId: created.sessionId,
										syncedMessageCount: 0,
										systemPrompt,
										toolSignature,
										updatedAt: new Date().toISOString(),
									});
								}
							} catch (setupError) {
								await cleanup();
								throw setupError;
							}
						} else if (liveSession.acpModelId !== acpModelId) {
							// Model or thinking tier changed on a warm session: switch in place.
							await liveSession.client.request("session/set_model", {
								sessionId: liveSession.sessionId,
								modelId: acpModelId,
							});
							liveSession.acpModelId = acpModelId;
						}

						activeClient = liveSession.client;
						activeSessionId = liveSession.sessionId;

						unsubscribeUpdate = liveSession.client.onUpdate((update: AcpSessionUpdate) => {
							if (stoppedForQuestion) return;
							if (update.sessionUpdate === "usage_update") {
								const size = typeof update.size === "number" && Number.isSafeInteger(update.size) && update.size > 0 ? update.size : undefined;
								const used = typeof update.used === "number" && Number.isSafeInteger(update.used) && update.used > 0 ? update.used : undefined;
								if (used !== undefined) {
									latestContextUsed = used;
								}
								if (size !== undefined) {
									latestContextWindow = size;
									if (liveSession) liveSession.latestContextWindow = size;
									if (currentAssistant) currentAssistant.cliContextWindow = size;
								}
								return;
							}

							if (update.sessionUpdate === "agent_thought_chunk") {
								const content = update.content as { type?: string; text?: string } | undefined;
								const text = content?.type === "text" ? content.text : undefined;
								if (!text) return;
								const msg = ensureAssistantMessage();
								textIndex = null;
								if (thinkingIndex === null) {
									thinkingIndex = msg.content.length;
									msg.content.push({ type: "thinking", thinking: "" });
								}
								const block = msg.content[thinkingIndex];
								if (block?.type === "thinking") {
									block.thinking += text;
									emit({ type: "message_update", message: msg, assistantMessageEvent: { type: "thinking_delta", contentIndex: thinkingIndex, delta: text, partial: msg } });
								}
								return;
							}

							if (update.sessionUpdate === "agent_message_chunk") {
								const content = update.content as { type?: string; text?: string } | undefined;
								const text = content?.type === "text" ? content.text : undefined;
								if (!text) return;
								const msg = ensureAssistantMessage();
								thinkingIndex = null;
								if (textIndex === null) {
									textIndex = msg.content.length;
									msg.content.push({ type: "text", text: "" });
								}
								const block = msg.content[textIndex];
								if (block?.type === "text") {
									block.text += text;
									emit({ type: "message_update", message: msg, assistantMessageEvent: { type: "text_delta", contentIndex: textIndex, delta: text, partial: msg } });
								}
							}
						});

						// Send only new delta messages when reusing a warm session; full history on cold start.
						const resolvedPrompt = ensureNonEmptyAcpPrompt(
							promptBlocks ?? buildAcpPromptBlocks(state.messages),
						);

						const result = await liveSession.client.request<AcpPromptResult>("session/prompt", {
							sessionId: liveSession.sessionId,
							prompt: resolvedPrompt,
						});

						const reason = stoppedForQuestion
							? "stop"
							: aborted
								? "aborted"
								: (result?.stopReason && STOP_REASONS[result.stopReason]) || "stop";

						if (currentAssistant && !stoppedForQuestion) {
							flushAssistantMessage(reason, result?.usage);
						} else {
							const normalized = normalizeAcpContextUsage(result?.usage, latestContextUsed, toolCallCount);
							if (normalized) {
								const lastAssistant = [...state.messages]
									.slice(initialCount)
									.reverse()
									.find((m): m is AssistantMessage => m.role === "assistant");
								if (lastAssistant) {
									lastAssistant.usage = normalized.contextUsage;
									if (result?.usage) {
										onUsage?.(normalized.rawUsage, `${model.provider}:${model.id}`);
									}
								}
							}
						}

						if (chatId && !aborted && !liveSession.client.isClosed) {
							const lastSyncedId = messageIdAt(state.messages, state.messages.length - 1);
							liveSession.syncedMessageCount = state.messages.length;
							liveSession.lastSyncedMessageId = lastSyncedId;
							savePersistedSession({
								sessionId: liveSession.sessionId,
								syncedMessageCount: liveSession.syncedMessageCount,
								lastSyncedMessageId: lastSyncedId,
								systemPrompt: liveSession.systemPrompt,
								toolSignature: liveSession.toolSignature,
								updatedAt: new Date().toISOString(),
							});
							liveChatSessions.set(chatId, liveSession);
							scheduleSessionIdleExpiry(liveSession, idleMs);
							shouldKeepAlive = true;
						}

						const newMessages = state.messages.slice(initialCount);
						const lastMessage = newMessages[newMessages.length - 1] ?? createAssistantSnapshot(model);
						emit({ type: "turn_end", message: lastMessage, toolResults: [] });
						emit({ type: "agent_end", messages: newMessages });
					} catch (error) {
						if (stoppedForQuestion) {
							if (chatId && liveSession && !liveSession.client.isClosed) {
								const lastSyncedId = messageIdAt(state.messages, state.messages.length - 1);
								liveSession.syncedMessageCount = state.messages.length;
								liveSession.lastSyncedMessageId = lastSyncedId;
								savePersistedSession({
									sessionId: liveSession.sessionId,
									syncedMessageCount: liveSession.syncedMessageCount,
									lastSyncedMessageId: lastSyncedId,
									systemPrompt: liveSession.systemPrompt,
									toolSignature: liveSession.toolSignature,
									updatedAt: new Date().toISOString(),
								});
								liveChatSessions.set(chatId, liveSession);
								scheduleSessionIdleExpiry(liveSession, idleMs);
								shouldKeepAlive = true;
							}
							const newMessages = state.messages.slice(initialCount);
							const lastMessage = newMessages[newMessages.length - 1] ?? createAssistantSnapshot(model);
							emit({ type: "turn_end", message: lastMessage, toolResults: [] });
							emit({ type: "agent_end", messages: newMessages });
						} else {
							const errMsg = error instanceof Error ? error.message : String(error);
							const msg = ensureAssistantMessage();
							flushAssistantMessage(aborted ? "aborted" : "error", undefined, errMsg);
							const newMessages = state.messages.slice(initialCount);
							emit({ type: "turn_end", message: msg, toolResults: [] });
							emit({ type: "agent_end", messages: newMessages });
						}
					} finally {
						unsubscribeUpdate?.();
						activeClient = null;
						activeSessionId = null;
						if (liveSession && !shouldKeepAlive) {
							await liveSession.cleanup();
						}
					}
				};
			}

			return Reflect.get(target, prop, receiver);
		},
	});

	return proxy;
}
