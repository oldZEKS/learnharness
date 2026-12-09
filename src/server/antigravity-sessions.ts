import fs from "node:fs";
import path from "node:path";

import { PATHS } from "../../config.ts";
import type { AcpSessionStore, PersistedAcpSessionRecord } from "../agent/antigravity/acp-agent.ts";
import { writeFileAtomicSync } from "../store/atomic-write.ts";

type PersistedSessionMap = Record<string, PersistedAcpSessionRecord>;

function isValidRecord(value: unknown): value is PersistedAcpSessionRecord {
	if (!value || typeof value !== "object" || Array.isArray(value)) return false;
	const record = value as Record<string, unknown>;
	return (
		typeof record.sessionId === "string"
		&& record.sessionId.trim().length > 0
		&& typeof record.syncedMessageCount === "number"
		&& Number.isInteger(record.syncedMessageCount)
		&& record.syncedMessageCount >= 0
		&& (record.lastSyncedMessageId === undefined || typeof record.lastSyncedMessageId === "string")
		&& (record.systemPrompt === undefined || typeof record.systemPrompt === "string")
		&& (record.toolSignature === undefined || typeof record.toolSignature === "string")
		&& typeof record.updatedAt === "string"
	);
}

function readMap(filePath: string): PersistedSessionMap {
	try {
		const raw = fs.readFileSync(filePath, "utf8");
		const parsed: unknown = JSON.parse(raw);
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
		const out: PersistedSessionMap = {};
		for (const [chatId, entry] of Object.entries(parsed as Record<string, unknown>)) {
			if (isValidRecord(entry)) out[chatId] = entry;
		}
		return out;
	} catch {
		return {};
	}
}

function writeMap(filePath: string, map: PersistedSessionMap): void {
	fs.mkdirSync(path.dirname(filePath), { recursive: true });
	writeFileAtomicSync(filePath, JSON.stringify(map, null, 2));
}

/**
 * File-backed `chatId -> agy sessionId` map so a LearnHarness session resumes
 * the exact same Antigravity ACP conversation across idle expiry, phase
 * handoffs, and server restarts.
 */
export function createFileAcpSessionStore(
	filePath = path.join(/* turbopackIgnore: true */ PATHS.data, "antigravity-sessions.json"),
): AcpSessionStore {
	return {
		get(chatId: string): PersistedAcpSessionRecord | null {
			const map = readMap(filePath);
			return map[chatId] ?? null;
		},
		set(chatId: string, record: PersistedAcpSessionRecord): void {
			const map = readMap(filePath);
			map[chatId] = record;
			writeMap(filePath, map);
		},
		delete(chatId: string): void {
			const map = readMap(filePath);
			if (!(chatId in map)) return;
			delete map[chatId];
			writeMap(filePath, map);
		},
	};
}

export const antigravitySessionStore = createFileAcpSessionStore();
