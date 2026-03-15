<script lang="ts">
  import { page } from '$app/stores';

  const navItems = [
    { href: '/', label: 'Overview' },
    { href: '/positions', label: 'Positions' },
    { href: '/strategies', label: 'Strategies' },
    { href: '/scanner', label: 'Scanner' },
    { href: '/backtest', label: 'Backtest' },
    { href: '/settings', label: 'Settings' }
  ];
</script>

<nav class="sidebar">
  <div class="logo">
    <span class="logo-text">Polybot</span>
    <span class="logo-sub">Trading Dashboard</span>
  </div>

  <ul class="nav-list">
    {#each navItems as item}
      <li>
        <a
          href={item.href}
          class="nav-link"
          class:active={$page.url.pathname === item.href}
        >
          {item.label}
        </a>
      </li>
    {/each}
  </ul>

  <div class="nav-footer">
    <span class="version">v0.1.0</span>
  </div>
</nav>

<style>
  .sidebar {
    position: fixed;
    top: 0;
    left: 0;
    width: 220px;
    height: 100vh;
    background: var(--bg-secondary);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    z-index: 100;
  }

  .logo {
    padding: 20px 20px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .logo-text {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text-primary);
  }

  .logo-sub {
    font-size: 0.7rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }

  .nav-list {
    list-style: none;
    padding: 12px 8px;
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .nav-link {
    display: block;
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 0.875rem;
    font-weight: 500;
    color: var(--text-secondary);
    transition: background 0.15s, color 0.15s;
  }

  .nav-link:hover {
    background: rgba(255, 255, 255, 0.04);
    color: var(--text-primary);
  }

  .nav-link.active {
    background: rgba(33, 150, 243, 0.12);
    color: var(--accent-blue);
  }

  .nav-footer {
    padding: 12px 20px;
    border-top: 1px solid var(--border);
  }

  .version {
    font-size: 0.7rem;
    color: var(--text-secondary);
  }
</style>
