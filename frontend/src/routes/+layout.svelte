<script>
    import '../app.css';
    import Nav from '$lib/components/Nav.svelte';
    import { startSSE, stopSSE } from '$lib/sse';
    import { onMount, onDestroy } from 'svelte';

    let { children } = $props();

    onMount(() => {
        startSSE();

        // Scroll reveal observer
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('visible');
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.08, rootMargin: '0px 0px -40px 0px' });

        document.querySelectorAll('.reveal').forEach(el => observer.observe(el));

        // Re-observe on DOM changes (route changes)
        const mutationObserver = new MutationObserver(() => {
            document.querySelectorAll('.reveal:not(.visible)').forEach(el => observer.observe(el));
        });
        mutationObserver.observe(document.body, { childList: true, subtree: true });

        return () => {
            observer.disconnect();
            mutationObserver.disconnect();
        };
    });

    onDestroy(() => stopSSE());
</script>

<div class="app">
    <Nav />
    <main class="main">
        <div class="page-bg"></div>
        {@render children()}
    </main>
</div>

<style>
    .app {
        display: flex;
        min-height: 100vh;
    }

    .main {
        flex: 1;
        margin-left: 240px;
        padding: 44px 52px;
        position: relative;
        max-width: 1440px;
    }

    /* Subtle gradient blob behind content */
    .page-bg {
        position: fixed;
        top: -20%;
        right: -10%;
        width: 600px;
        height: 600px;
        background: radial-gradient(
            ellipse at center,
            rgba(99, 102, 241, 0.06) 0%,
            rgba(139, 92, 246, 0.03) 40%,
            transparent 70%
        );
        pointer-events: none;
        z-index: 0;
    }

    @media (max-width: 900px) {
        .main {
            margin-left: 0;
            padding: 24px 20px;
            padding-top: 76px;
        }
    }
</style>
