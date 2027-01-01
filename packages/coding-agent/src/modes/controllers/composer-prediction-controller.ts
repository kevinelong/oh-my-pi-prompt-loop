import { type AgentMessage, isExcludedFromContext } from "@oh-my-pi/pi-agent-core";
import type { AssistantMessage } from "@oh-my-pi/pi-ai";
import { canCacheTurnEndSideTurn } from "@oh-my-pi/pi-catalog/compat/side-turn-cache";
import { signal } from "@oh-my-pi/pi-tui";
import type { MeterProvider } from "@opentelemetry/api";
import { logger } from "@oh-my-pi/pi-utils";
import { EVAL_STATE_CONTEXT_TYPE, isEvalStateContext } from "../../eval/state";
import type { AgentViewSession } from "../../session/agent-session-handle";
import {
	COMPOSER_PREDICTION_MAX_TOKENS,
	COMPOSER_PREDICTION_USAGE_PURPOSE,
	composerPredictionCapFits,
	parseComposerPredictionReply,
	renderComposerPredictionPrompt,
} from "../../session/composer-prediction";
import { COMPLETION_TEXT_MAX_CHARS, completionRecord } from "../../session/model-usage-journal";
import { isAdvisorCard } from "../../session/queued-messages";
import { cfgComposerPredictionAlternatives, cfgComposerPredictionTimeoutMs, cfgComposerPredictions } from "../settings";
import type { InteractiveModeContext } from "../types";
import {
	type PredictionOutcome,
	recordPredictionRequest,
	recordPredictionResolved,
	recordPredictionShown,
} from "./composer-prediction-telemetry";

/**
 * The message a prediction is keyed on: the last one that reaches the model and is not an advisor
 * card. Silent advisor notes and rows kept out of context (an extension's stats line sent with
 * `excludeFromContext`) land after the turn without changing what the user would reply to. So does
 * the eval runtime snapshot, which a resumed session appends after its transcript at startup.
 */
function predictionAnchor(session: AgentViewSession): AgentMessage | undefined {
	const messages = session.messages;
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if (isAdvisorCard(message) || isExcludedFromContext(message) || isEvalStateContext(message)) continue;
		return message;
	}
	return undefined;
}

/** The conversation point a prediction was made for: a new message or session invalidates it. */
interface PredictionSource {
	session: AgentViewSession;
	lastMessage: AgentMessage | undefined;
	/** Session file and entry the request branched from; its usage is recorded there. */
	sessionId: string;
	leafId: string | null;
	/** `provider/model` serving the request, for metrics. */
	model: string;
}

interface Prediction {
	/** Alternatives, most likely first; one unless `composer.predictionAlternatives` is on. */
	choices: readonly string[];
	source: PredictionSource;
	/** `performance.now()` when the composer first displayed the prediction; unset while never displayed. */
	shownAt: number | undefined;
	/** Time from first display to the first insert; unset while not inserted or inserted before any display. */
	acceptDelayMs: number | undefined;
	/** Local history offer IDs in rank order; unset before the alternatives are seen or used. */
	offerIds?: readonly number[];
	/** Rank of the alternative the user inserted last; unset while none was inserted. */
	rank: number | undefined;
}

type PredictionContext = Pick<InteractiveModeContext, "settings" | "viewSession" | "focusedAgentId" | "composer">;

export interface AutomaticPromptLimits {
	minutes: number;
	tokens: number;
	dollars: number;
	turns: number;
}

export interface AutomaticPromptStatus {
	turns: number;
	limits: AutomaticPromptLimits;
	elapsedMs: number;
	tokens: number;
	dollars: number;
}

interface AutomaticPromptRun {
	startedAt: number;
	startedTokens: number;
	startedDollars: number;
	limits: AutomaticPromptLimits;
	session: AgentViewSession;
	seen: Set<string>;
	turns: number;
}

/** Everything but letters and digits, so prompts differing only in case or punctuation fold together. */
const NON_WORD = /[^\p{L}\p{N}]+/gu;

function promptKey(text: string): string {
	return text.toLowerCase().replace(NON_WORD, " ").trim();
}

function userMessageText(message: AgentMessage): string | undefined {
	if (message.role !== "user") return undefined;
	if (typeof message.content === "string") return message.content;
	return message.content
		.filter(part => part.type === "text")
		.map(part => part.text)
		.join(" ");
}

/**
 * Composer predictions: once a turn completes, run an ephemeral side turn on
 * the session's model and context (the same prompt prefix, so it reads the
 * prompt cache) asking for the user's likely next message, or with
 * `composer.predictionAlternatives` up to four of them, then offer them in the
 * empty composer. Tab or Right inserts one; nothing is sent.
 */
export class ComposerPredictionController {
	readonly #ctx: PredictionContext;
	/** Overrides `composer.predictionTimeoutMs` for this controller; unset follows the setting live. */
	readonly #deadlineMs: number | undefined;
	/** Metrics sink; the global provider when unset. */
	readonly #meterProvider: MeterProvider | undefined;
	#abort: AbortController | undefined;
	#automaticRun: AutomaticPromptRun | undefined;
	readonly #onAutomaticStop: ((reason: string) => void) | undefined;
	/** Reactive: the composer's ghost reads {@link choices}, so offering or retiring repaints it. */
	readonly #prediction = signal<Prediction | undefined>(undefined);
	#restoredBranch: { entryId: string; leafId: string | null; current: boolean } | undefined;

	constructor(
		ctx: PredictionContext,
		options: {
			deadlineMs?: number;
			meterProvider?: MeterProvider;
			onAutomaticStop?: (reason: string) => void;
		} = {},
	) {
		this.#ctx = ctx;
		this.#deadlineMs = options.deadlineMs;
		this.#meterProvider = options.meterProvider;
		this.#onAutomaticStop = options.onAutomaticStop;
	}

	/** Start submitting predicted follow-ups, bounded by all four caller-selected limits. */
	startAutomatic(limits: AutomaticPromptLimits): void {
		if (this.#ctx.focusedAgentId !== undefined) throw new Error("Auto-prompt is available only in the main session");
		const session = this.#ctx.viewSession;
		const stats = session.getSessionStats();
		const seen = new Set(
			session.messages
				.map(userMessageText)
				.filter((text): text is string => text !== undefined)
				.map(promptKey)
				.filter(Boolean),
		);
		this.#automaticRun = {
			startedAt: Date.now(),
			startedTokens: stats.tokens.total,
			startedDollars: stats.cost,
			limits,
			session,
			seen,
			turns: 0,
		};
		this.request();
	}

	/** Current auto-prompt counters, if a bounded run is active. */
	getAutomaticStatus(): AutomaticPromptStatus | undefined {
		const run = this.#automaticRun;
		if (!run) return undefined;
		const stats = run.session.getSessionStats();
		return {
			turns: run.turns,
			limits: run.limits,
			elapsedMs: Date.now() - run.startedAt,
			tokens: Math.max(0, stats.tokens.total - run.startedTokens),
			dollars: Math.max(0, stats.cost - run.startedDollars),
		};
	}

	/** Stop automatic follow-ups without interrupting a turn already in progress. */
	stopAutomatic(): boolean {
		if (!this.#automaticRun) return false;
		this.#automaticRun = undefined;
		this.cancel();
		return true;
	}

	/** The prediction's alternatives for the conversation as it stands now, most likely first, if one is ready. */
	get choices(): readonly string[] | undefined {
		const prediction = this.#prediction();
		if (!prediction || !this.#isCurrent(prediction.source)) return undefined;
		return prediction.choices;
	}

	/** Restore only an already-journaled reply on the active branch; never start a side turn. */
	restore(): void {
		this.cancel();
		if (!cfgComposerPredictions.get(this.#ctx.settings) || this.#ctx.focusedAgentId !== undefined) return;
		const session = this.#ctx.viewSession;
		if (session.isStreaming || session.isCompacting || this.#ctx.composer.text()) return;
		const branch = session.sessionManager.getBranch();
		for (let index = branch.length - 1; index >= 0; index--) {
			const entry = branch[index]!;
			// The same rows `predictionAnchor` looks past, in either persisted form.
			if (entry.type === "message") {
				if (
					!isAdvisorCard(entry.message) &&
					!isExcludedFromContext(entry.message) &&
					!isEvalStateContext(entry.message)
				) {
					return;
				}
			} else if (entry.type === "custom_message") {
				if (
					entry.customType !== "advisor" &&
					entry.customType !== EVAL_STATE_CONTEXT_TYPE &&
					!entry.excludeFromContext
				) {
					return;
				}
			} else if (entry.type === "compaction" || entry.type === "branch_summary" || entry.type === "reset_boundary") {
				return;
			} else if (entry.type === "model_usage" && entry.purpose === COMPOSER_PREDICTION_USAGE_PURPOSE) {
				// A missing, failed, declined or never-offered latest reply must not revive an older prediction.
				// Records written before `offered` existed are taken at their reply.
				if (
					entry.stopReason !== "stop" ||
					entry.activeLeafId !== undefined ||
					entry.completion?.offered === false ||
					!entry.completion?.reply
				) {
					return;
				}
				const alternatives = cfgComposerPredictionAlternatives.get(this.#ctx.settings);
				// Legacy records do not say whether newlines separated alternatives or wrapped one reply.
				if (!alternatives && /[\r\n]/.test(entry.completion.reply.trim())) return;
				const choices = parseComposerPredictionReply(entry.completion.reply, alternatives);
				if (!choices) return;
				// Set before the signal: the composer re-reads `choices`, which checks this branch.
				this.#restoredBranch = {
					entryId: entry.id,
					leafId: session.sessionManager.getLeafId(),
					current: true,
				};
				this.#prediction.set({
					choices,
					source: {
						session,
						lastMessage: predictionAnchor(session),
						sessionId: session.sessionManager.getSessionId(),
						leafId: entry.parentId,
						model: `${entry.provider}/${entry.model}`,
					},
					shownAt: undefined,
					acceptDelayMs: undefined,
					rank: undefined,
				});
				return;
			}
		}
	}

	/** Predict the next message for the turn that just completed, superseding any earlier prediction. */
	request(): void {
		this.cancel();
		if (this.#automaticRun && this.#automaticRun.session !== this.#ctx.viewSession) {
			this.#stopAutomatic("the active session changed");
			return;
		}
		if (!cfgComposerPredictions.get(this.#ctx.settings) && !this.#automaticRun) return;
		// A focused subagent's "user" is the parent agent, not the person at the composer.
		if (this.#ctx.focusedAgentId !== undefined) return;
		const session = this.#ctx.viewSession;
		// Any draft, even whitespace, keeps the ghost hidden (it shows only over a prefix of the
		// prediction), and a compaction would rewrite the history the prediction reads: skip the
		// billed request either way.
		const model = session.model;
		if (this.#automaticRun) {
			const limitReason = this.#automaticLimitReason();
			if (limitReason) {
				this.#stopAutomatic(limitReason);
				return;
			}
		}
		// A draft blocks the request in either mode: the ghost shows over a prefix of the prediction, so
		// with text in the composer there is nothing it could add, and an automatic run ends here rather
		// than paying for a reply nobody would read. (The guard was automatic-run-only for a while, and
		// the suite's "does not request while ... drafted" case caught it: two billed requests over drafts.)
		if (this.#ctx.composer.text()) {
			if (this.#automaticRun) this.#stopAutomatic("a composer draft was entered");
			return;
		}
		if (!model) {
			if (this.#automaticRun) this.#stopAutomatic("the session has no model selected");
			return;
		}
		if (!canCacheTurnEndSideTurn(model)) {
			if (this.#automaticRun) this.#stopAutomatic("the model cannot cache side turns");
			return;
		}
		if (session.isStreaming || session.isCompacting) {
			if (this.#automaticRun) this.#stopAutomatic("the session is busy");
			return;
		}
		const abort = new AbortController();
		this.#abort = abort;
		const source: PredictionSource = {
			session,
			lastMessage: predictionAnchor(session),
			// The journal id: after `/fresh` or with an SDK provider id, `session.sessionId` is the
			// provider-facing id, which the usage ledger rejects.
			sessionId: session.sessionManager.getSessionId(),
			leafId: session.sessionManager.getLeafId(),
			model: `${model.provider}/${model.id}`,
		};
		void this.#run(
			source,
			abort,
			this.#automaticRun ? true : cfgComposerPredictionAlternatives.get(this.#ctx.settings),
		);
	}

	/** The composer painted the current prediction; its first painted frame counts it as shown. */
	shown(): void {
		const prediction = this.#prediction.peek();
		if (!prediction || prediction.shownAt !== undefined || !this.#isCurrent(prediction.source)) return;
		prediction.shownAt = performance.now();
		this.#journalOffers(prediction);
		recordPredictionShown(prediction.source.model, prediction.choices.length, this.#meterProvider);
	}

	/** Journal the inserted alternative immediately; metrics count the last insert before retirement. */
	accepted(rank: number): void {
		const prediction = this.#prediction.peek();
		if (!prediction || !this.#isCurrent(prediction.source)) return;
		this.#journalOffers(prediction);
		const offerId = prediction.offerIds?.[rank];
		if (offerId !== undefined) prediction.source.session.sessionManager.recordPredictionAcceptance(offerId);
		// An insert before any frame painted the ghost is outside the metrics' shown population.
		if (prediction.rank === undefined && prediction.shownAt !== undefined) {
			prediction.acceptDelayMs = performance.now() - prediction.shownAt;
		}
		prediction.rank = rank;
	}

	/** Abort an in-flight prediction and retire the shown one. */
	cancel(): void {
		this.#abort?.abort();
		this.#abort = undefined;
		const prediction = this.#prediction.peek();
		this.#restoredBranch = undefined;
		if (!prediction) return;
		// Resolved on retirement, so an accepted prediction counts the alternative the user kept.
		const { source, choices, shownAt, rank, acceptDelayMs } = prediction;
		if (rank === undefined) {
			// Only a prediction the user saw can have been ignored.
			if (shownAt !== undefined) {
				recordPredictionResolved(
					{ result: "ignored" },
					source.model,
					choices.length,
					performance.now() - shownAt,
					this.#meterProvider,
				);
			}
		} else if (acceptDelayMs !== undefined) {
			recordPredictionResolved(
				{ result: "accepted", rank },
				source.model,
				choices.length,
				acceptDelayMs,
				this.#meterProvider,
			);
		}
		this.#prediction.set(undefined);
	}

	#journalOffers(prediction: Prediction): void {
		const { session, leafId } = prediction.source;
		if (leafId !== null) {
			prediction.offerIds ??= session.sessionManager.recordPredictionOffers(leafId, prediction.choices);
		}
	}

	async #run(source: PredictionSource, abort: AbortController, alternatives: boolean): Promise<void> {
		const startedAt = performance.now();
		const deadline = AbortSignal.timeout(this.#deadlineMs ?? cfgComposerPredictionTimeoutMs.get(this.#ctx.settings));
		let outcome: PredictionOutcome = "error";
		let offered: number | undefined;
		let offeredReply: string | undefined;
		// A finished reply's usage is journaled once the request settles, so its record can say whether the reply was
		// offered. Attempts that did not finish are journaled as they arrive.
		let pendingUsage: AssistantMessage | undefined;
		try {
			const { replyText, assistantMessage } = await source.session.runEphemeralTurn({
				promptText: renderComposerPredictionPrompt(alternatives),
				maxTokens: composerPredictionCapFits(source.session) ? COMPOSER_PREDICTION_MAX_TOKENS : undefined,
				minimizeEffort: true,
				signal: AbortSignal.any([abort.signal, deadline]),
				onUsage: message => {
					if (pendingUsage) this.#recordUsage(source, pendingUsage);
					pendingUsage = undefined;
					if (message.stopReason === "stop") pendingUsage = message;
					else this.#recordUsage(source, message);
				},
			});
			const choices = parseComposerPredictionReply(replyText, alternatives);
			if (!choices && assistantMessage.stopReason === "length") {
				logger.debug("Composer prediction ran out of output tokens before a usable reply", {
					model: source.model,
					outputTokens: assistantMessage.usage.output,
				});
			}
			if (this.#automaticRun) {
				outcome = await this.#submitAutomatic(source, abort, choices);
			} else {
				outcome = this.#offer(source, abort, choices);
			}
			if (outcome === "offered") {
				offered = choices?.length;
				offeredReply = replyText;
			} else if (outcome === "submitted") {
				offered = choices?.length;
			}
		} catch (error) {
			outcome = abort.signal.aborted ? "cancelled" : deadline.aborted ? "timeout" : "error";
			if (outcome === "error") logger.debug("Composer prediction failed", { error: String(error) });
			if (this.#automaticRun && (outcome === "error" || outcome === "timeout")) {
				this.#stopAutomatic(
					outcome === "timeout" ? "the prediction request timed out" : "the prediction request failed",
				);
			}
		} finally {
			if (this.#abort === abort) this.#abort = undefined;
			if (pendingUsage) this.#recordUsage(source, pendingUsage, offeredReply);
		}
		recordPredictionRequest(outcome, source.model, performance.now() - startedAt, offered, this.#meterProvider);
	}

	async #submitAutomatic(
		source: PredictionSource,
		abort: AbortController,
		choices: string[] | undefined,
	): Promise<PredictionOutcome> {
		const run = this.#automaticRun;
		if (!run || run.session !== source.session || this.#abort !== abort) return "cancelled";
		if (!this.#isCurrent(source)) {
			this.#stopAutomatic("the conversation changed while a prediction was running");
			return "stale";
		}
		if (!choices?.length) {
			this.#stopAutomatic("the model returned no useful next prompt (NO_PREDICTION or no usable reply)");
			return "skipped";
		}
		if (this.#ctx.composer.text()) {
			this.#stopAutomatic("a composer draft was entered");
			return "stale";
		}
		const limitReason = this.#automaticLimitReason();
		if (limitReason) {
			this.#stopAutomatic(limitReason);
			return "skipped";
		}
		const choice = choices.find(text => !run.seen.has(promptKey(text)));
		if (!choice) {
			this.#stopAutomatic("all suggested follow-ups repeated an earlier prompt");
			return "skipped";
		}
		if (source.session.isStreaming || source.session.isCompacting) {
			this.#stopAutomatic("the session became busy before the next prompt could be sent");
			return "cancelled";
		}
		run.seen.add(promptKey(choice));
		run.turns++;
		try {
			void source.session.prompt(choice).then(
				submitted => {
					if (!submitted) this.#stopAutomatic("the session did not accept the next prompt");
				},
				error => {
					logger.debug("Automatic prompt submission failed", { error: String(error) });
					this.#stopAutomatic("the next prompt could not be submitted");
				},
			);
			return "submitted";
		} catch (error) {
			logger.debug("Automatic prompt submission failed", { error: String(error) });
			this.#stopAutomatic("the next prompt could not be submitted");
			return "error";
		}
	}

	#stopAutomatic(reason: string): void {
		if (!this.#automaticRun) return;
		this.#automaticRun = undefined;
		this.cancel();
		this.#onAutomaticStop?.(reason);
	}

	#automaticLimitReason(): string | undefined {
		const run = this.#automaticRun;
		if (!run) return undefined;
		const status = this.getAutomaticStatus()!;
		if (status.elapsedMs >= run.limits.minutes * 60_000) return "time limit reached";
		if (status.tokens >= run.limits.tokens) return "token limit reached";
		if (status.dollars >= run.limits.dollars) return "spend limit reached";
		if (run.turns >= run.limits.turns) return "turn limit reached";
		return undefined;
	}

	/** Offer settled alternatives as the composer prediction when it is still wanted; returns how it settled. */
	#offer(source: PredictionSource, abort: AbortController, choices: string[] | undefined): PredictionOutcome {
		if (this.#abort !== abort) return "cancelled";
		if (!this.#isCurrent(source)) return "stale";
		if (!choices) return "skipped";
		// Counted as shown by the composer's first frame that paints it (`shown()`), not here.
		this.#prediction.set({ choices, source, shownAt: undefined, acceptDelayMs: undefined, rank: undefined });
		return "offered";
	}

	/**
	 * Journal one billed attempt. A finished reply records whether it was `offered`, the only kind `restore()` revives;
	 * an offered one keeps the text that was offered, which a provider's final message can lack.
	 */
	#recordUsage(source: PredictionSource, message: AssistantMessage, offeredReply?: string): void {
		try {
			// The prompt is a static template, so only the reply is kept.
			const completion = completionRecord(undefined, message);
			if (message.stopReason === "stop") {
				completion.offered = offeredReply !== undefined;
				if (offeredReply !== undefined && offeredReply.length <= COMPLETION_TEXT_MAX_CHARS) {
					completion.reply = offeredReply;
				}
			}
			source.session.sessionManager.appendModelUsage(
				{
					purpose: COMPOSER_PREDICTION_USAGE_PURPOSE,
					api: message.api,
					provider: message.provider,
					model: message.model,
					usage: message.usage,
					stopReason: message.stopReason,
					errorMessage: message.errorMessage,
					duration: message.duration,
					ttft: message.ttft,
					conversationReadAt: message.timestamp,
					completion,
				},
				{ sessionId: source.sessionId, parentId: source.leafId },
			);
		} catch (error) {
			logger.debug("Failed to persist composer prediction usage", { error: String(error) });
		}
	}

	#isCurrent(source: PredictionSource): boolean {
		const session = source.session;
		if (
			this.#ctx.viewSession !== session ||
			session.sessionManager.getSessionId() !== source.sessionId ||
			predictionAnchor(session) !== source.lastMessage
		) {
			return false;
		}
		const branch = this.#restoredBranch;
		if (!branch) return true;
		const leafId = session.sessionManager.getLeafId();
		if (branch.leafId !== leafId) {
			branch.leafId = leafId;
			branch.current = session.sessionManager.getBranch().some(entry => entry.id === branch.entryId);
		}
		return branch.current;
	}
}
