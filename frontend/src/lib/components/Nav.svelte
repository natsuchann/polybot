<script lang="ts">
    import { bot } from '$lib/stores/bot.svelte';
    import { page } from '$app/state';
    import Mascot from './Mascot.svelte';

    const links = [
        { href: '/', label: 'Dashboard', icon: 'grid' },
        { href: '/positions', label: 'Positions', icon: 'layers' },
        { href: '/trades', label: 'Trades', icon: 'activity' },
        { href: '/strategies', label: 'Strategies', icon: 'zap' },
        { href: '/scanner', label: 'Scanner', icon: 'search' },
        { href: '/settings', label: 'Settings', icon: 'sliders' },
    ];

    function isActive(href: string): boolean {
        if (href === '/') return page.url.pathname === '/';
        return page.url.pathname.startsWith(href);
    }
</script>

<nav class="nav">
    <div class="brand">
        <Mascot size={36} />
        <div class="brand-text">
            <span class="brand-name">Polybot</span>
            <span class="brand-tag">FLB</span>
        </div>
    </div>

    <div class="links">
        {#each links as link}
            <a href={link.href} class="link" class:active={isActive(link.href)}>
                <svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    {#if link.icon === 'grid'}
                        <rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>
                    {:else if link.icon === 'layers'}
                        <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
                    {:else if link.icon === 'activity'}
                        <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
                    {:else if link.icon === 'zap'}
                        <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>
                    {:else if link.icon === 'search'}
                        <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
                    {:else if link.icon === 'sliders'}
                        <line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>
                    {/if}
                </svg>
                <span>{link.label}</span>
            </a>
        {/each}
    </div>

    <div class="status-card">
        <div class="status-dot" class:connected={bot.connected} class:halted={bot.isHalted}></div>
        <div class="status-info">
            <span class="status-label">
                {bot.isHalted ? 'Halted' : (bot.connected ? 'Connected' : 'Offline')}
            </span>
            <span class="status-mode">{bot.mode}</span>
        </div>
    </div>
</nav>

<style>
    .nav {
        position: fixed;
        top: 0;
        left: 0;
        bottom: 0;
        width: 240px;
        display: flex;
        flex-direction: column;
        background: var(--bg-nav);
        backdrop-filter: blur(20px) saturate(1.5);
        -webkit-backdrop-filter: blur(20px) saturate(1.5);
        border-right: 1px solid var(--border);
        padding: 24px 14px 20px;
        z-index: 100;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0 10px;
        margin-bottom: 32px;
    }

    .brand-text {
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .brand-name {
        font-size: 1.05rem;
        font-weight: 650;
        letter-spacing: -0.03em;
        color: var(--text-primary);
    }

    .brand-tag {
        font-size: 0.6rem;
        font-weight: 600;
        color: white;
        background: linear-gradient(135deg, #6366F1, #8B5CF6);
        padding: 2px 7px;
        border-radius: 5px;
        letter-spacing: 0.04em;
    }

    .links {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 2px;
    }

    .link {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 10px 13px;
        border-radius: var(--radius-sm);
        color: var(--text-secondary);
        font-size: 0.875rem;
        font-weight: 460;
        transition: all var(--duration) var(--ease-out);
        position: relative;
    }

    .link:hover {
        color: var(--text-primary);
        background: rgba(0, 0, 0, 0.03);
    }

    .link:active {
        transform: scale(0.98);
        transition-duration: var(--duration-fast);
    }

    .link.active {
        color: var(--accent);
        background: var(--accent-soft);
        font-weight: 530;
    }

    .icon {
        flex-shrink: 0;
        opacity: 0.55;
        transition: opacity var(--duration) var(--ease-out);
    }

    .link:hover .icon { opacity: 0.8; }
    .link.active .icon { opacity: 1; }

    .status-card {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 14px;
        border-radius: var(--radius-md);
        background: var(--bg-subtle);
        border: 1px solid var(--border);
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--text-disabled);
        flex-shrink: 0;
        transition: all var(--duration) var(--ease-out);
    }

    .status-dot.connected {
        background: var(--green);
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.4);
        animation: pulse 2.5s ease-in-out infinite;
    }

    .status-dot.halted {
        background: var(--red);
        box-shadow: 0 0 8px rgba(239, 68, 68, 0.4);
    }

    .status-info {
        display: flex;
        flex-direction: column;
        gap: 1px;
    }

    .status-label {
        font-size: 0.8rem;
        font-weight: 520;
        color: var(--text-primary);
    }

    .status-mode {
        font-size: 0.68rem;
        color: var(--text-tertiary);
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    @media (max-width: 900px) {
        .nav {
            position: fixed;
            top: 0; left: 0; right: 0;
            bottom: auto;
            width: 100%;
            flex-direction: row;
            align-items: center;
            padding: 10px 16px;
            border-right: none;
            border-bottom: 1px solid var(--border);
        }
        .brand { margin-bottom: 0; }
        .links { flex-direction: row; overflow-x: auto; gap: 2px; flex: 1; }
        .link span { display: none; }
        .link { padding: 8px 10px; }
        .status-card { display: none; }
    }
</style>
