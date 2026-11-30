import { execFile } from "node:child_process"
import { createHash } from "node:crypto"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { promisify } from "node:util"

import { Plugin } from "@opencode/plugin"

const execFileAsync = promisify(execFile)
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..")
const scriptPath = path.join(repoRoot, ".github", "hooks", "stop_check.py")
const maxHandbacks = 3
const timeoutMs = 200_000

interface Verdict {
  decision?: string
  reason?: string
}

interface TurnMark {
  origin?: string
  handback?: boolean
}

interface StopState {
  origin: string
  handbacks: number
  capped: boolean
}

interface Marked {
  metadata?: Record<string, unknown>
}

interface ItemState {
  handback: boolean
  type: string
}

const errorText = (cause: unknown) => (cause instanceof Error ? cause.message : String(cause))

const hashID = (origin: string, kind: string) =>
  `msg_${createHash("sha256").update(`${origin}\0${kind}`).digest("hex").slice(0, 32)}`

const stateKey = (sessionID: string) => `omlx.stop-check.${sessionID}`
const itemKey = (sessionID: string, inboxID: string) => `omlx.stop-check.item.${sessionID}.${inboxID}`

const runStopCheck = async (): Promise<Verdict> => {
  const { stdout } = await execFileAsync(
    "uv",
    ["run", "--no-sync", "--python", "3.12", "python", scriptPath],
    {
      cwd: repoRoot,
      encoding: "utf8",
      env: { ...process.env, UV_OFFLINE: "1", UV_PYTHON_DOWNLOADS: "never" },
      maxBuffer: 4 * 1024 * 1024,
      timeout: timeoutMs,
    },
  )
  return JSON.parse(stdout.trim()) as Verdict
}

const markOf = (message: Marked): TurnMark | undefined => {
  const value = message.metadata?.omlxStopCheck
  if (typeof value !== "object" || value === null) return undefined
  const mark = value as Partial<TurnMark>
  if (typeof mark.origin !== "string") return undefined
  return { origin: mark.origin, handback: mark.handback === true }
}

export default Plugin.define({
  id: "omlx.stop-check",
  async setup(ctx) {
    const active = new Set<string>()
    const queuedInputs = new Map<string, string[]>()
    const pendingInitial = new Map<string, string>()
    const chains = new Map<string, Promise<void>>()
    const controller = new AbortController()

    const forgetInput = (sessionID: string, inboxID: string) => {
      const items = queuedInputs.get(sessionID)
      if (!items) return
      const remaining = items.filter((id) => id !== inboxID)
      if (remaining.length) queuedInputs.set(sessionID, remaining)
      else queuedInputs.delete(sessionID)
    }

    const isRelevantSession = async (sessionID: string) => {
      const session = await ctx.session.get({ sessionID })
      return !session.parentID && !session.time.archived && session.projectID === ctx.location.project.id
    }

    const loadState = async (sessionID: string): Promise<StopState | undefined> => {
      const value = await ctx.storage.get(stateKey(sessionID))
      if (typeof value !== "object" || value === null) return undefined
      const candidate: Record<string, unknown> = value as Record<string, unknown>
      const origin = candidate["origin"]
      const handbacks = candidate["handbacks"]
      if (typeof origin !== "string" || typeof handbacks !== "number" || !Number.isInteger(handbacks)) return undefined
      return { origin, handbacks, capped: candidate["capped"] === true }
    }

    const loadItem = async (sessionID: string, inboxID: string): Promise<ItemState | undefined> => {
      const value = await ctx.storage.get(itemKey(sessionID, inboxID))
      if (typeof value !== "object" || value === null) return undefined
      const candidate: Record<string, unknown> = value as Record<string, unknown>
      if (typeof candidate["type"] !== "string") return undefined
      return { type: candidate["type"], handback: candidate["handback"] === true }
    }

    const withState = (sessionID: string, task: (state: StopState | undefined) => Promise<void>) => {
      const previous = chains.get(sessionID) ?? Promise.resolve()
      const next = previous.catch(() => {}).then(async () => {
        await task(await loadState(sessionID))
      })
      chains.set(sessionID, next)
      return next.finally(() => {
        if (chains.get(sessionID) === next) chains.delete(sessionID)
      })
    }

    const idle = await ctx.session.hook("experimental.idle", async ({ sessionID }) => {
      if (!(await isRelevantSession(sessionID))) return
      await withState(sessionID, async (stored) => {
        const state = stored ?? { origin: sessionID, handbacks: 0, capped: false }
        if (state.capped) return

        let verdict: Verdict
        try {
          verdict = await runStopCheck()
        } catch (cause) {
          verdict = {
            decision: "block",
            reason: `Stop validation could not run: ${errorText(cause)}`,
          }
        }
        if (verdict.decision !== "block" || !verdict.reason) return

        if (state.handbacks >= maxHandbacks) {
          await ctx.storage.set(stateKey(sessionID), { ...state, capped: true })
          throw new Error(
            `Stop validation still had findings after ${maxHandbacks} hand-backs. OpenCode stopped retrying to avoid a loop.\n\n${verdict.reason}`,
          )
        }

        const handback = state.handbacks + 1
        await ctx.session.synthetic({
          id: hashID(state.origin, `handback-${handback}`),
          metadata: { omlxStopCheck: { origin: state.origin, handback: true } },
          sessionID,
          text: verdict.reason,
        })
        await ctx.storage.set(stateKey(sessionID), { ...state, handbacks: handback })
      })
    })

    const handleDelivery = (sessionID: string, inboxID: string) =>
      withState(sessionID, async () => {
        const item = await loadItem(sessionID, inboxID)
        await ctx.storage.remove(itemKey(sessionID, inboxID))
        forgetInput(sessionID, inboxID)
        if (pendingInitial.get(sessionID) !== inboxID) return
        pendingInitial.delete(sessionID)
        if (!item || item.type !== "user" || item.handback) return
        await ctx.storage.set(stateKey(sessionID), { origin: inboxID, handbacks: 0, capped: false })
      })

    const events = ctx.event.subscribe({
      signal: controller.signal,
      types: [
        "session.execution.started",
        "session.execution.succeeded",
        "session.execution.failed",
        "session.execution.interrupted",
        "session.inbox.enqueued",
        "session.inbox.delivered",
        "session.inbox.cancelled",
      ],
    })
    const consume = (async () => {
      try {
        for await (const event of events) {
          try {
            if (event.type === "session.execution.started") {
              active.add(event.data.sessionID)
              const sessionID = event.data.sessionID
              const items = queuedInputs.get(sessionID)
              const initial = items?.shift()
              if (items?.length) queuedInputs.set(sessionID, items)
              else queuedInputs.delete(sessionID)
              if (initial) pendingInitial.set(sessionID, initial)
              else pendingInitial.delete(sessionID)
              continue
            }
            if (
              event.type === "session.execution.succeeded" ||
              event.type === "session.execution.failed" ||
              event.type === "session.execution.interrupted"
            ) {
              active.delete(event.data.sessionID)
              pendingInitial.delete(event.data.sessionID)
              continue
            }
            if (!(await isRelevantSession(event.data.sessionID))) continue
            if (event.type === "session.inbox.enqueued") {
              const { item } = event.data
              const metadata = item.type === "synthetic" || item.type === "user" ? item.payload.metadata : undefined
              const handback = markOf({ metadata })?.handback === true
              await ctx.storage.set(itemKey(event.data.sessionID, event.data.inboxID), {
                type: item.type,
                handback,
              })
              if (item.type === "user" && !handback) {
                const items = queuedInputs.get(event.data.sessionID) ?? []
                items.push(event.data.inboxID)
                queuedInputs.set(event.data.sessionID, items)
              }
              continue
            }
            if (event.type === "session.inbox.cancelled") {
              forgetInput(event.data.sessionID, event.data.inboxID)
              if (pendingInitial.get(event.data.sessionID) === event.data.inboxID) {
                pendingInitial.delete(event.data.sessionID)
              }
              continue
            }
            await handleDelivery(event.data.sessionID, event.data.inboxID)
          } catch (cause) {
            console.error(`omlx stop check event failed: ${errorText(cause)}`)
          }
        }
      } catch (cause) {
        if (!controller.signal.aborted) console.error(`omlx stop check events stopped: ${errorText(cause)}`)
      }
    })()

    return async () => {
      controller.abort()
      await idle.dispose()
      await consume
    }
  },
})
