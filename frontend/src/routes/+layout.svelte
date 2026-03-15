<script lang="ts">
  import '../app.css';
  import Nav from '$lib/components/Nav.svelte';

  let { children } = $props();
</script>

<Nav />

<main class="content">
  {@render children()}
</main>

<style>
  .content {
    margin-left: 220px;
    padding: 24px 32px;
    min-height: 100vh;
  }
</style>
