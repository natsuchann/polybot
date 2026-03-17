<script>
    import { page } from '$app/state';
    import Mascot from '$lib/components/Mascot.svelte';
</script>

<div class="error-page">
    <Mascot size={100} mood="neutral" />
    <h1>{page.status}</h1>
    <p>{page.error?.message || 'Something went wrong'}</p>
    <a href="/">Back to Dashboard</a>
</div>

<style>
    .error-page {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 60vh;
        gap: 16px;
        background: var(--bg-page);
        padding: 40px 24px;
        text-align: center;
    }

    h1 {
        font-size: 3rem;
        font-weight: 700;
        letter-spacing: -0.04em;
        color: var(--text-primary);
        margin: 0;
    }

    p {
        font-size: 1rem;
        color: var(--text-secondary);
        margin: 0;
        max-width: 400px;
    }

    a {
        margin-top: 8px;
        font-size: 0.88rem;
        font-weight: 550;
        color: var(--accent);
        text-decoration: none;
        padding: 10px 24px;
        border-radius: var(--radius-sm);
        background: var(--accent-soft);
        transition: all var(--duration) var(--ease-out);
    }

    a:hover {
        background: var(--accent);
        color: white;
    }
</style>
