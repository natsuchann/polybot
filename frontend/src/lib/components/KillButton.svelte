<script lang="ts">
    import { killBot } from '$lib/api';

    let showConfirm = $state(false);
    let killing = $state(false);
    let error = $state('');
    let needsToken = $state(false);
    let token = $state('');

    async function handleKill() {
        killing = true;
        error = '';
        try {
            await killBot(needsToken ? token : undefined);
            showConfirm = false;
            needsToken = false;
            token = '';
        } catch (e) {
            const msg = e instanceof Error ? e.message : 'Kill failed';
            if (msg === 'unauthorized' && !needsToken) {
                needsToken = true;
                error = '';
            } else if (msg === 'unauthorized') {
                error = 'Invalid token';
            } else {
                error = msg;
            }
        } finally {
            killing = false;
        }
    }
</script>

<button class="kill-btn" onclick={() => showConfirm = true}>
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
        <circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>
    </svg>
    Emergency Kill
</button>

{#if showConfirm}
    <!-- svelte-ignore a11y_click_events_have_key_events -->
    <div class="overlay" role="dialog" aria-modal="true" aria-label="Kill switch confirmation" onclick={() => showConfirm = false}>
        <!-- svelte-ignore a11y_click_events_have_key_events a11y_no_static_element_interactions -->
        <div class="modal" role="document" onclick={(e) => e.stopPropagation()}>
            <div class="modal-icon">
                <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="1.5" stroke-linecap="round">
                    <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
                    <line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>
                </svg>
            </div>
            <h3>Kill Switch</h3>
            <p>This will immediately stop all trading activity and cancel pending orders.</p>
            {#if needsToken}
                <input
                    class="token-input"
                    type="password"
                    placeholder="Enter kill token"
                    bind:value={token}
                    onkeydown={(e) => { if (e.key === 'Enter') handleKill(); }}
                />
            {/if}
            {#if error}
                <p class="error">{error}</p>
            {/if}
            <div class="actions">
                <button class="btn cancel" onclick={() => showConfirm = false}>Cancel</button>
                <button class="btn confirm" onclick={handleKill} disabled={killing}>
                    {killing ? 'Stopping...' : 'Confirm Kill'}
                </button>
            </div>
        </div>
    </div>
{/if}

<style>
    .kill-btn {
        display: inline-flex; align-items: center; gap: 8px;
        padding: 10px 20px; border-radius: var(--radius-sm);
        background: var(--red-soft); color: var(--red);
        font-weight: 600; font-size: 0.85rem;
        border: 1px solid rgba(239, 68, 68, 0.12);
        transition: all var(--duration) var(--ease-out);
    }
    .kill-btn:hover { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.25); transform: translateY(-1px); }
    .kill-btn:active { transform: translateY(0); transition-duration: var(--duration-fast); }

    .overlay {
        position: fixed; inset: 0;
        background: rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
        display: flex; align-items: center; justify-content: center; z-index: 1000;
        animation: fadeUp 0.2s var(--ease-out);
    }

    .modal {
        background: var(--bg-surface);
        border: 1px solid var(--border-hover);
        border-radius: var(--radius-lg);
        padding: 32px;
        max-width: 380px; width: 90%;
        text-align: center;
        box-shadow: var(--shadow-xl);
        animation: fadeInScale 0.25s var(--ease-out);
    }

    .modal-icon { margin-bottom: 16px; }
    .modal h3 { margin: 0 0 8px 0; font-size: 1.1rem; font-weight: 620; }
    .modal p { color: var(--text-secondary); font-size: 0.85rem; line-height: 1.5; margin: 0 0 24px 0; }
    .token-input {
        width: 100%;
        padding: 10px 14px;
        border-radius: var(--radius-sm);
        border: 1px solid var(--border);
        background: var(--bg-page);
        color: var(--text-primary);
        font-family: var(--mono);
        font-size: 0.85rem;
        margin-bottom: 12px;
        outline: none;
        transition: border-color var(--duration) var(--ease-out);
    }
    .token-input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
    .error { color: var(--red); font-size: 0.82rem; }

    .actions { display: flex; gap: 10px; }

    .btn {
        flex: 1; padding: 11px 20px; border-radius: var(--radius-sm);
        font-weight: 600; font-size: 0.85rem; transition: all var(--duration) var(--ease-out);
    }
    .cancel { background: var(--bg-page); border: 1px solid var(--border); color: var(--text-primary); }
    .cancel:hover { background: var(--bg-subtle); }
    .confirm { background: var(--red); color: white; }
    .confirm:hover { opacity: 0.9; }
    .confirm:disabled { opacity: 0.4; cursor: not-allowed; }
</style>
