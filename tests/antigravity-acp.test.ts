import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import test from "node:test";
import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";

import { Agent } from "@earendil-works/pi-agent-core";
import { buildAcpPromptBlocks, closeLiveAcpSession, createAcpFrontendAgent, isLearnHarnessPermissionRequest, normalizeAcpContextUsage } from "../src/agent/antigravity/acp-agent.ts";
import { AcpClient } from "../src/agent/antigravity/acp-client.ts";
import { resolveAntigravityBinary } from "../src/agent/antigravity/binary.ts";
import { inspectAntigravityInstallation } from "../src/agent/antigravity/installation.ts";
import { ANTIGRAVITY_MODELS, toAcpModelId } from "../src/agent/antigravity/provider.ts";
import { streamAntigravity } from "../src/agent/antigravity/stream.ts";
import { ensureNonEmptyAcpPrompt, hasAcpPromptContent, toAcpPromptBlocks } from "../src/agent/antigravity/transcript.ts";
import { calculateContextTokens } from "../src/core/compaction.ts";
import { measuredContextTokens } from "../src/core/context-usage.ts";
import { ANTIGRAVITY_MINIMUM_VERSION } from "../src/core/contracts/antigravity.ts";
import { createFileAcpSessionStore } from "../src/server/antigravity-sessions.ts";

test("resolveAntigravityBinary finds agy.exe in Windows LOCALAPPDATA\\agy\\bin", () => {
	const target = "C:\\Users\\dev\\AppData\\Local\\agy\\bin\\agy.exe";
	const found = resolveAntigravityBinary({
		env: { PATH: "", LOCALAPPDATA: "C:\\Users\\dev\\AppData\\Local" },
		platform: "win32",
		homeDir: "C:\\Users\\dev",
		isExecutable: (p) => p === target,
	});
	assert.equal(found, target);
});

test("inspectAntigravityInstallation classifies version states", async () => {
	const missing = await inspectAntigravityInstallation(() => null);
	assert.equal(missing.state, "not-found");

	const ok = await inspectAntigravityInstallation(
		() => "/usr/local/bin/agy",
		async () => "1.5.20\n",
	);
	assert.equal(ok.state, "meets-minimum");
	assert.equal(ok.version, "1.5.20");
	assert.equal(ok.minimumVersion, ANTIGRAVITY_MINIMUM_VERSION);

	const old = await inspectAntigravityInstallation(
		() => "/usr/local/bin/agy",
		async () => "1.4.0\n",
	);
	assert.equal(old.state, "update-required");
	assert.equal(old.version, "1.4.0");
});

test("toAcpModelId maps base models and thinking levels cleanly", () => {
	assert.equal(toAcpModelId("gemini-4-neon", "low"), "gemini-4-neon-low");
	assert.equal(toAcpModelId("gemini-4-neon", "medium"), "gemini-4-neon-medium");
	assert.equal(toAcpModelId("gemini-4-neon", "xhigh"), "gemini-4-neon-xhigh");
	assert.equal(toAcpModelId("gemini-4-carbon", "xhigh"), "gemini-4-carbon-high");
	assert.equal(toAcpModelId("claude-sonnet-5-5", undefined), "claude-sonnet-5-5-medium");
	assert.equal(toAcpModelId("gemini-pro-orchestrator-neon", "high"), "gemini-pro-orchestrator-neon");
	assert.ok(ANTIGRAVITY_MODELS.some((m) => m.id === "gemini-4-neon"));
});

test("toAcpPromptBlocks preserves text and images", () => {
	const blocks = toAcpPromptBlocks([
		{
			role: "user",
			content: [
				{ type: "text", text: "What is in this diagram?" },
				{ type: "image", data: "AAAA", mimeType: "image/png" },
			],
			timestamp: 1,
		},
	]);
	assert.deepEqual(blocks, [
		{ type: "text", text: "What is in this diagram?" },
		{ type: "image", data: "AAAA", mimeType: "image/png" },
	]);
});

test("isLearnHarnessPermissionRequest approves only mcp_learnharness_* tools", () => {
	assert.equal(isLearnHarnessPermissionRequest({ toolCall: { name: "mcp_learnharness_ask_user_question" } }), true);
	assert.equal(isLearnHarnessPermissionRequest({ toolCall: { title: "Run mcp_learnharness_probe" } }), true);
	assert.equal(isLearnHarnessPermissionRequest({ toolCall: { name: "ls" } }), false);
	assert.equal(isLearnHarnessPermissionRequest({ toolCall: { name: "run_command", title: "Run shell" } }), false);
});

test("AcpClient replies to session/request_permission for both string and numeric JSON-RPC ids", async () => {
	const stdin = new PassThrough();
	const stdout = new PassThrough();
	const stderr = new PassThrough();
	const child = Object.assign(new EventEmitter(), {
		stdin,
		stdout,
		stderr,
		kill: () => true,
	}) as unknown as ChildProcessWithoutNullStreams;

	const written: string[] = [];
	stdin.on("data", (chunk: Buffer) => {
		written.push(chunk.toString("utf8"));
	});

	const client = new AcpClient(child, isLearnHarnessPermissionRequest);

	stdout.write(`${JSON.stringify({
		jsonrpc: "2.0",
		id: "1",
		method: "session/request_permission",
		params: {
			toolCall: { name: "mcp_learnharness_ask_user_question" },
			options: [{ optionId: "allow", kind: "allow_always" }],
		},
	})}\n`);

	stdout.write(`${JSON.stringify({
		jsonrpc: "2.0",
		id: 2,
		method: "session/request_permission",
		params: {
			toolCall: { name: "run_command" },
			options: [
				{ optionId: "allow", kind: "allow_once" },
				{ optionId: "deny", kind: "reject_once" },
			],
		},
	})}\n`);

	await new Promise((resolve) => setTimeout(resolve, 25));
	client.close();

	const replies = written.join("").trim().split("\n").map((line) => JSON.parse(line) as { id: string | number; result: { outcome: { outcome: string; optionId?: string } } });
	assert.equal(replies.length, 2);
	assert.strictEqual(replies[0]?.id, "1");
	assert.deepEqual(replies[0]?.result.outcome, { outcome: "selected", optionId: "allow" });
	assert.strictEqual(replies[1]?.id, 2);
	assert.deepEqual(replies[1]?.result.outcome, { outcome: "selected", optionId: "deny" });
});

test("buildAcpPromptBlocks converts custom subagent-steer markers and skips UI-only plan blocks", () => {
	const steerBlocks = buildAcpPromptBlocks([
		{
			id: "msg_steer",
			role: "custom",
			customType: "subagent-steer",
			content: "The figure is ready: Figure 1.",
			display: true,
			details: {},
			timestamp: 1,
		},
	]);
	assert.deepEqual(steerBlocks, [{ type: "text", text: "The figure is ready: Figure 1." }]);
	assert.equal(hasAcpPromptContent(steerBlocks), true);

	const uiOnlyBlocks = buildAcpPromptBlocks([
		{
			id: "msg_plan",
			role: "custom",
			customType: "plan-block",
			content: "",
			display: true,
			details: {},
			timestamp: 2,
		},
	]);
	assert.deepEqual(uiOnlyBlocks, []);
	assert.equal(hasAcpPromptContent(uiOnlyBlocks), false);
	assert.deepEqual(ensureNonEmptyAcpPrompt(uiOnlyBlocks), [{ type: "text", text: "Continue." }]);
});

test("runVisualMaker routes Antigravity provider through ACP MCP tools instead of pi-ai tool loop", { timeout: 10000 }, async () => {
	const { runVisualMaker } = await import("../src/agent/subagents/visual-maker.ts");
	const { streamAntigravity } = await import("../src/agent/antigravity/stream.ts");

	const sampleSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80" viewBox="0 0 120 80"><rect width="120" height="80" fill="white"/><circle cx="60" cy="40" r="20" fill="black"/></svg>`;
	// 1x1 valid PNG
	const tinyPng = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64");
	let renderCalls = 0;

	const fakeAcpScript = `
		const readline = require("node:readline");
		const rl = readline.createInterface({ input: process.stdin });
		let mcpUrl = null;
		let mcpAuth = null;
		const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
		async function callMcp(method, params) {
			const res = await fetch(mcpUrl, {
				method: "POST",
				headers: { "Content-Type": "application/json", Authorization: mcpAuth },
				body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
			});
			return res.json();
		}
		rl.on("line", async (line) => {
			const msg = JSON.parse(line);
			if (msg.method === "initialize") {
				send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } });
			} else if (msg.method === "session/new") {
				const srv = msg.params.mcpServers[0];
				mcpUrl = srv.url;
				mcpAuth = srv.headers.find((h) => h.name === "Authorization").value;
				send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: "sess_vm", models: { currentModelId: "gemini-4-neon-medium" } } });
			} else if (msg.method === "session/set_model") {
				send({ jsonrpc: "2.0", id: msg.id, result: {} });
			} else if (msg.method === "session/prompt") {
				await callMcp("tools/call", { name: "write_svg", arguments: { svg: ${JSON.stringify(sampleSvg)} } });
				const rendered = await callMcp("tools/call", { name: "render_svg", arguments: {} });
				const hasImage = Array.isArray(rendered?.result?.content) && rendered.result.content.some((c) => c.type === "image");
				if (!hasImage) throw new Error("render_svg did not return an image block");
				send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "sess_vm", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Verified circle diagram." } } } });
				send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 10, outputTokens: 5 } } });
			}
		});
	`;

	const result = await runVisualMaker(
		{ brief: "Draw a circle" },
		{
			engine: {
				model: ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-4-neon")!,
				streamFn: streamAntigravity,
				level: "medium",
			},
			headless: {
				unavailableReason: () => null,
				renderSvg: async () => {
					renderCalls++;
					return tinyPng;
				},
				renderPdfPages: async () => [],
				screenshotDemo: async () => tinyPng,
			} as never,
			runAcp: (_args, options) => spawn(process.execPath, ["-e", fakeAcpScript], { cwd: options.cwd, env: options.env, stdio: ["pipe", "pipe", "pipe"] }),
		},
	);

	assert.equal(result.svg, sampleSvg);
	assert.equal(result.notes, "Verified circle diagram.");
	assert.equal(renderCalls, 1);
});

test("normalizeAcpContextUsage prevents multi-step cumulative usage from triggering false compaction", () => {
	const normalized = normalizeAcpContextUsage(
		{ inputTokens: 50_000, cachedReadTokens: 250_000, outputTokens: 25_000, thoughtTokens: 5_000, totalTokens: 330_000 },
		48_000,
		9,
	);
	assert.ok(normalized);
	assert.equal(normalized.rawUsage.totalTokens, 330_000);
	assert.equal(normalized.contextUsage.totalTokens, 48_000);
	assert.equal(calculateContextTokens(normalized.contextUsage), 48_000);
	const msg = {
		id: "msg_1",
		role: "assistant" as const,
		content: [{ type: "text" as const, text: "Done" }],
		api: "antigravity-acp" as const,
		provider: "antigravity",
		model: "gemini-4-neon",
		usage: normalized.contextUsage,
		stopReason: "stop" as const,
		timestamp: 1,
	};
	assert.equal(measuredContextTokens([msg]), 48_000);

	const cancelledOnlyUsed = normalizeAcpContextUsage(undefined, 42_000, 1);
	assert.ok(cancelledOnlyUsed);
	assert.equal(cancelledOnlyUsed.contextUsage.totalTokens, 42_000);
	assert.equal(cancelledOnlyUsed.contextUsage.input, 42_000);

	const multiToolFallback = normalizeAcpContextUsage(
		{ inputTokens: 60_000, cachedReadTokens: 240_000, outputTokens: 0, totalTokens: 300_000 },
		undefined,
		5,
	);
	assert.ok(multiToolFallback);
	assert.equal(multiToolFallback.contextUsage.totalTokens, 50_000);
	assert.equal(multiToolFallback.rawUsage.totalTokens, 300_000);
});

test("createAcpFrontendAgent keeps 1:1 session via session/resume across idle expiry, phase switches, and restarts, with fallback", { timeout: 15000 }, async () => {
	const dir = mkdtempSync(join(tmpdir(), "lh-acp-session-test-"));
	const storeFile = join(dir, "antigravity-sessions.json");
	const logFile = join(dir, "rpc-log.jsonl");
	const sessionStore = createFileAcpSessionStore(storeFile);
	const chatId = "chat_1to1_test";
	const model = ANTIGRAVITY_MODELS.find((m) => m.id === "gemini-4-neon")!;

	// Fake `agy acp` binary script that records all ACP calls to logFile and supports
	// session/new, session/resume (unless `failResume` flag is written), and session/prompt.
	const failMarker = join(dir, "fail-resume");
	const fakeAcpScript = `
		const fs = require("node:fs");
		const readline = require("node:readline");
		const rl = readline.createInterface({ input: process.stdin });
		const logFile = ${JSON.stringify(logFile)};
		const failMarker = ${JSON.stringify(failMarker)};
		const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\\n");
		const log = (entry) => fs.appendFileSync(logFile, JSON.stringify(entry) + "\\n");
		let counter = 0;
		rl.on("line", (line) => {
			if (!line.trim()) return;
			const msg = JSON.parse(line);
			log({ method: msg.method, params: msg.params });
			if (msg.method === "initialize") {
				send({ jsonrpc: "2.0", id: msg.id, result: { protocolVersion: 1 } });
			} else if (msg.method === "session/new") {
				counter += 1;
				const sid = "sess_new_" + counter;
				send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: sid, models: { currentModelId: "gemini-4-neon-medium" } } });
			} else if (msg.method === "session/resume") {
				if (fs.existsSync(failMarker)) {
					send({ jsonrpc: "2.0", id: msg.id, error: { code: -32001, message: "Session not found" } });
				} else {
					send({ jsonrpc: "2.0", id: msg.id, result: { sessionId: msg.params.sessionId, models: { currentModelId: "gemini-4-neon-medium" } } });
				}
			} else if (msg.method === "session/set_model") {
				send({ jsonrpc: "2.0", id: msg.id, result: {} });
			} else if (msg.method === "session/prompt") {
				send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: msg.params.sessionId, update: { sessionUpdate: "usage_update", used: 1200, size: 1048576 } } });
				send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: msg.params.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } } } });
				send({ jsonrpc: "2.0", id: msg.id, result: { stopReason: "end_turn", usage: { inputTokens: 1200, outputTokens: 10, totalTokens: 1210 } } });
			}
		});
	`;

	const runAcp = (_args: string[], options: { cwd: string; env: NodeJS.ProcessEnv }) =>
		spawn(process.execPath, ["-e", fakeAcpScript], { cwd: options.cwd, env: options.env, stdio: ["pipe", "pipe", "pipe"] });

	const readRpcLog = () => {
		return readFileSync(logFile, "utf8").trim().split("\n").map((l) => JSON.parse(l) as { method: string; params: Record<string, unknown> });
	};

	const baseAgent = new Agent({
		sessionId: chatId,
		initialState: {
			systemPrompt: "Prober instructions",
			model,
			thinkingLevel: "medium",
			tools: [],
			messages: [{ id: "u1", role: "user", content: "Turn 1", timestamp: 1 } as never],
		},
		streamFn: streamAntigravity,
	});

	try {
		// Turn 1: cold start -> session/new ("sess_new_1")
		const agent1 = createAcpFrontendAgent(baseAgent, { chatId, sessionStore, idleMs: 25, runAcp });
		await agent1.continue();
		assert.equal(sessionStore.get(chatId)?.sessionId, "sess_new_1");

		// Wait past idle timeout so in-memory process is closed
		await new Promise((resolve) => setTimeout(resolve, 60));

		// Turn 2: after idle expiry -> session/resume ("sess_new_1"), sends only Turn 2 delta
		baseAgent.state.messages.push({ id: "u2", role: "user", content: "Turn 2", timestamp: 2 } as never);
		await agent1.continue();

		// Turn 3: Prober -> Teacher phase change (new Agent with new systemPrompt) -> session/resume ("sess_new_1") with phase update + Turn 3 delta
		const teacherBase = new Agent({
			sessionId: chatId,
			initialState: {
				systemPrompt: "Teacher instructions",
				model,
				thinkingLevel: "medium",
				tools: [],
				messages: [
					...baseAgent.state.messages.filter((m) => (m as { role?: string }).role !== "system"),
					{ id: "u3", role: "user", content: "Turn 3", timestamp: 3 } as never,
				],
			},
			streamFn: streamAntigravity,
		});
		const teacherAgent = createAcpFrontendAgent(teacherBase, { chatId, sessionStore, idleMs: 5_000, runAcp });
		await teacherAgent.continue();

		// Turn 4: simulate server restart (clear in-memory live+known map, keep disk sessionStore)
		await closeLiveAcpSession(chatId);
		const restartBase = new Agent({
			sessionId: chatId,
			initialState: {
				systemPrompt: "Teacher instructions",
				model,
				thinkingLevel: "medium",
				tools: [],
				messages: [
					...teacherBase.state.messages.filter((m) => (m as { role?: string }).role !== "system"),
					{ id: "u4", role: "user", content: "Turn 4", timestamp: 4 } as never,
				],
			},
			streamFn: streamAntigravity,
		});
		const agentAfterRestart = createAcpFrontendAgent(restartBase, { chatId, sessionStore, idleMs: 5_000, runAcp });
		await agentAfterRestart.continue();

		let entries = readRpcLog();
		assert.equal(entries.filter((e) => e.method === "session/new").length, 1);
		const resumes = entries.filter((e) => e.method === "session/resume");
		assert.equal(resumes.length, 3);
		for (const r of resumes) assert.equal(r.params.sessionId, "sess_new_1");

		const prompts = entries.filter((e) => e.method === "session/prompt");
		assert.equal(prompts.length, 4);
		const p2Text = ((prompts[1]!.params.prompt as Array<{ text?: string }>).map((b) => b.text).join("\n"));
		assert.ok(p2Text.includes("Turn 2") && !p2Text.includes("Turn 1"));
		const p3Text = ((prompts[2]!.params.prompt as Array<{ text?: string }>).map((b) => b.text).join("\n"));
		assert.ok(p3Text.includes("Teacher instructions") && p3Text.includes("Turn 3") && !p3Text.includes("Turn 2"));
		const p4Text = ((prompts[3]!.params.prompt as Array<{ text?: string }>).map((b) => b.text).join("\n"));
		assert.ok(p4Text.includes("Turn 4") && !p4Text.includes("Turn 3"));

		// Turn 5: if upstream agy rejects session/resume, fall back cleanly to session/new with full history
		await closeLiveAcpSession(chatId);
		writeFileSync(failMarker, "1");
		const fallbackBase = new Agent({
			sessionId: chatId,
			initialState: {
				systemPrompt: "Teacher instructions",
				model,
				thinkingLevel: "medium",
				tools: [],
				messages: [
					...restartBase.state.messages.filter((m) => (m as { role?: string }).role !== "system"),
					{ id: "u5", role: "user", content: "Turn 5", timestamp: 5 } as never,
				],
			},
			streamFn: streamAntigravity,
		});
		const agentFallback = createAcpFrontendAgent(fallbackBase, { chatId, sessionStore, idleMs: 5_000, runAcp });
		await agentFallback.continue();

		entries = readRpcLog();
		assert.equal(entries.filter((e) => e.method === "session/new").length, 2);
		assert.equal(sessionStore.get(chatId)?.sessionId, "sess_new_1"); // fresh child counter=1
		const lastPrompt = entries.filter((e) => e.method === "session/prompt").at(-1)!;
		const lastText = ((lastPrompt.params.prompt as Array<{ text?: string }>).map((b) => b.text).join("\n"));
		assert.ok(lastText.includes("Turn 1") && lastText.includes("Turn 5"));

		// Turn 6: genuine compaction marker starts a fresh session/new rather than resuming old context
		const compactedBase = new Agent({
			sessionId: chatId,
			initialState: {
				systemPrompt: "Teacher instructions",
				model,
				thinkingLevel: "medium",
				tools: [],
				messages: [
					...fallbackBase.state.messages.filter((m) => (m as { role?: string }).role !== "system"),
					{
						id: "cmp_1",
						role: "custom",
						customType: "compaction",
						content: "[SESSION HISTORY COMPACTED] Summary of earlier turns.",
						display: true,
						details: { firstKeptMessageId: "u5", tokensBefore: 160_000, model: "antigravity:gemini-4-neon", at: "2026-12-09T00:00:00Z" },
						timestamp: 6,
					} as never,
					{ id: "u6", role: "user", content: "Turn 6", timestamp: 7 } as never,
				],
			},
			streamFn: streamAntigravity,
		});
		const agentCompacted = createAcpFrontendAgent(compactedBase, { chatId, sessionStore, idleMs: 5_000, runAcp });
		await agentCompacted.continue();

		entries = readRpcLog();
		assert.equal(entries.filter((e) => e.method === "session/new").length, 3);
		const compactedPrompt = entries.filter((e) => e.method === "session/prompt").at(-1)!;
		const compactedText = ((compactedPrompt.params.prompt as Array<{ text?: string }>).map((b) => b.text).join("\n"));
		assert.ok(compactedText.includes("Summary of earlier turns.") && compactedText.includes("Turn 6") && !compactedText.includes("Turn 1"));
	} finally {
		await closeLiveAcpSession(chatId);
		rmSync(dir, { recursive: true, force: true });
	}
});
