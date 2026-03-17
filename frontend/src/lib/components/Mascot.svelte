<script lang="ts">
    let { size = 64, mood = 'happy' }: { size?: number; mood?: string } = $props();
</script>

<div class="mascot-wrap" style="width: {size}px; height: {size}px">
    <svg viewBox="0 0 120 140" fill="none" xmlns="http://www.w3.org/2000/svg" class="mascot">
        <!-- Antenna -->
        <line x1="60" y1="18" x2="60" y2="6" stroke="url(#antenna-grad)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="60" cy="4" r="4" fill="url(#accent-grad)"/>

        <!-- Head -->
        <rect x="24" y="18" width="72" height="62" rx="20" fill="url(#head-grad)"/>

        <!-- Face shine -->
        <rect x="30" y="22" width="60" height="30" rx="14" fill="white" opacity="0.15"/>

        <!-- Eyes -->
        <g class="eyes">
            <circle cx="44" cy="46" r="6" fill="#1D1D1F"/>
            <circle cx="76" cy="46" r="6" fill="#1D1D1F"/>
            <!-- Eye sparkles -->
            <circle cx="46" cy="43" r="2" fill="white" opacity="0.9"/>
            <circle cx="78" cy="43" r="2" fill="white" opacity="0.9"/>
        </g>

        <!-- Mouth -->
        {#if mood === 'happy'}
            <path d="M50 60 Q60 68 70 60" stroke="#1D1D1F" stroke-width="2.5" stroke-linecap="round" fill="none"/>
        {:else if mood === 'thinking'}
            <circle cx="60" cy="62" r="3.5" fill="#1D1D1F"/>
        {:else}
            <line x1="48" y1="62" x2="72" y2="62" stroke="#1D1D1F" stroke-width="2.5" stroke-linecap="round"/>
        {/if}

        <!-- Body -->
        <rect x="34" y="84" width="52" height="36" rx="14" fill="url(#body-grad)"/>

        <!-- Body shine -->
        <rect x="40" y="87" width="40" height="16" rx="8" fill="white" opacity="0.12"/>

        <!-- Arms -->
        <rect x="14" y="88" width="18" height="10" rx="5" fill="url(#arm-grad)" class="arm-left"/>
        <rect x="88" y="88" width="18" height="10" rx="5" fill="url(#arm-grad)" class="arm-right"/>

        <!-- Belly detail -->
        <circle cx="60" cy="102" r="5" fill="white" opacity="0.2"/>

        <!-- Feet -->
        <rect x="38" y="118" width="16" height="8" rx="4" fill="url(#body-grad)"/>
        <rect x="66" y="118" width="16" height="8" rx="4" fill="url(#body-grad)"/>

        <defs>
            <linearGradient id="accent-grad" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#6366F1"/>
                <stop offset="100%" stop-color="#8B5CF6"/>
            </linearGradient>
            <linearGradient id="antenna-grad" x1="60" y1="18" x2="60" y2="6" gradientUnits="userSpaceOnUse">
                <stop stop-color="#6366F1"/>
                <stop offset="1" stop-color="#A78BFA"/>
            </linearGradient>
            <linearGradient id="head-grad" x1="24" y1="18" x2="96" y2="80" gradientUnits="userSpaceOnUse">
                <stop stop-color="#6366F1"/>
                <stop offset="1" stop-color="#818CF8"/>
            </linearGradient>
            <linearGradient id="body-grad" x1="34" y1="84" x2="86" y2="120" gradientUnits="userSpaceOnUse">
                <stop stop-color="#818CF8"/>
                <stop offset="1" stop-color="#A78BFA"/>
            </linearGradient>
            <linearGradient id="arm-grad" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop stop-color="#818CF8"/>
                <stop offset="1" stop-color="#A78BFA"/>
            </linearGradient>
        </defs>
    </svg>
</div>

<style>
    .mascot-wrap {
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }

    .mascot {
        width: 100%;
        height: 100%;
        animation: float 3s ease-in-out infinite;
        filter: drop-shadow(0 4px 12px rgba(99, 102, 241, 0.2));
    }

    .eyes {
        animation: blink 4s ease-in-out infinite;
        transform-origin: center 46px;
    }

    .arm-left {
        animation: wave-left 2.5s ease-in-out infinite;
        transform-origin: 32px 93px;
    }

    .arm-right {
        animation: wave-right 2.5s ease-in-out infinite 0.3s;
        transform-origin: 88px 93px;
    }

    @keyframes wave-left {
        0%, 100% { transform: rotate(0deg); }
        50%      { transform: rotate(-6deg); }
    }

    @keyframes wave-right {
        0%, 100% { transform: rotate(0deg); }
        50%      { transform: rotate(6deg); }
    }
</style>
