/**
 * ISL Vision - Modern Landing Page JavaScript Interactions
 * Features: Sticky navbar, mobile menu, stats counters, gesture filter & expander,
 * gallery filter & lightbox, video player modal, smooth scrolling & scroll spy.
 */

document.addEventListener('DOMContentLoaded', () => {

    // ==========================================
    // 1. NAVBAR SCROLL & ACTIVE LINK SPY
    // ==========================================
    const navbar = document.querySelector('.navbar');
    const navLinks = document.querySelectorAll('.nav-link');
    const sections = document.querySelectorAll('section[id]');

    function handleScroll() {
        if (window.scrollY > 40) {
            navbar.classList.add('scrolled');
        } else {
            navbar.classList.remove('scrolled');
        }

        // Active section spy
        let currentSectionId = '';
        sections.forEach(section => {
            const sectionTop = section.offsetTop - 120;
            const sectionHeight = section.offsetHeight;
            if (window.scrollY >= sectionTop && window.scrollY < sectionTop + sectionHeight) {
                currentSectionId = section.getAttribute('id');
            }
        });

        navLinks.forEach(link => {
            link.classList.remove('active');
            if (link.getAttribute('href') === `#${currentSectionId}`) {
                link.classList.add('active');
            }
        });
    }

    window.addEventListener('scroll', handleScroll, { passive: true });
    handleScroll();

    // ==========================================
    // 2. MOBILE HAMBURGER MENU
    // ==========================================
    const hamburger = document.querySelector('.nav-hamburger');
    const navMenu = document.querySelector('.nav-menu');

    if (hamburger && navMenu) {
        hamburger.addEventListener('click', () => {
            navMenu.classList.toggle('mobile-open');
            const isOpen = navMenu.classList.contains('mobile-open');
            hamburger.setAttribute('aria-expanded', isOpen);
            
            // Hamburger animation
            const spans = hamburger.querySelectorAll('span');
            if (isOpen) {
                spans[0].style.transform = 'translateY(8.5px) rotate(45deg)';
                spans[1].style.opacity = '0';
                spans[2].style.transform = 'translateY(-8.5px) rotate(-45deg)';
            } else {
                spans[0].style.transform = 'none';
                spans[1].style.opacity = '1';
                spans[2].style.transform = 'none';
            }
        });

        // Close menu on link click
        navLinks.forEach(link => {
            link.addEventListener('click', () => {
                navMenu.classList.remove('mobile-open');
                const spans = hamburger.querySelectorAll('span');
                spans[0].style.transform = 'none';
                spans[1].style.opacity = '1';
                spans[2].style.transform = 'none';
            });
        });

        // Close on outside click
        document.addEventListener('click', (e) => {
            if (!navbar.contains(e.target) && navMenu.classList.contains('mobile-open')) {
                navMenu.classList.remove('mobile-open');
                const spans = hamburger.querySelectorAll('span');
                spans[0].style.transform = 'none';
                spans[1].style.opacity = '1';
                spans[2].style.transform = 'none';
            }
        });
    }

    // ==========================================
    // 3. ANIMATED STATISTICS COUNTERS
    // ==========================================
    const statsSection = document.querySelector('.stats-section');
    const statCounters = document.querySelectorAll('.stat-number');
    let hasAnimatedStats = false;

    if (statsSection && statCounters.length > 0) {
        const statsObserver = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting && !hasAnimatedStats) {
                    hasAnimatedStats = true;
                    animateCounters();
                }
            });
        }, { threshold: 0.25 });

        statsObserver.observe(statsSection);
    }

    function animateCounters() {
        statCounters.forEach(counter => {
            const targetVal = counter.getAttribute('data-target');
            if (!targetVal) return;

            // Handle non-numeric text like "AI" or "Real-Time"
            if (isNaN(parseInt(targetVal))) {
                counter.innerText = targetVal;
                return;
            }

            const target = parseInt(targetVal, 10);
            const suffix = counter.getAttribute('data-suffix') || '';
            const duration = 1800; // ms
            const stepTime = 20;
            const steps = duration / stepTime;
            const increment = target / steps;
            let current = 0;

            const timer = setInterval(() => {
                current += increment;
                if (current >= target) {
                    counter.innerText = target + suffix;
                    clearInterval(timer);
                } else {
                    counter.innerText = Math.floor(current) + suffix;
                }
            }, stepTime);
        });
    }

    // ==========================================
    // 4. LEARN ISL GESTURE FILTERING & EXPANDER
    // ==========================================
    const learnFilterTabs = document.querySelectorAll('.learn-filter-tabs .filter-tab');
    const gestureCards = document.querySelectorAll('.gesture-card');
    const exploreMoreBtn = document.getElementById('exploreMoreSignsBtn');
    let isExpanded = false;

    if (learnFilterTabs.length > 0) {
        learnFilterTabs.forEach(tab => {
            tab.addEventListener('click', () => {
                learnFilterTabs.forEach(t => t.classList.remove('active'));
                tab.classList.add('active');

                const filter = tab.getAttribute('data-filter');

                gestureCards.forEach(card => {
                    const category = card.getAttribute('data-category');
                    const isExtra = card.classList.contains('extra-sign');

                    if (filter === 'all') {
                        if (!isExtra || isExpanded) {
                            card.style.display = 'flex';
                        } else {
                            card.style.display = 'none';
                        }
                    } else if (category === filter) {
                        card.style.display = 'flex';
                    } else {
                        card.style.display = 'none';
                    }
                });
            });
        });
    }

    if (exploreMoreBtn) {
        exploreMoreBtn.addEventListener('click', () => {
            isExpanded = !isExpanded;
            const extraSigns = document.querySelectorAll('.extra-sign');
            
            extraSigns.forEach(sign => {
                sign.style.display = isExpanded ? 'flex' : 'none';
            });

            exploreMoreBtn.innerHTML = isExpanded 
                ? 'Show Fewer Signs ↑' 
                : 'Explore More Signs (' + extraSigns.length + ' More) →';
        });
    }

    // ==========================================
    // 5. ISL GALLERY FILTERING & LIGHTBOX MODAL
    // ==========================================
    const galleryFilterTabs = document.querySelectorAll('.gallery-filter-tabs .filter-tab');
    const galleryCards = document.querySelectorAll('.gallery-card');
    const galleryModal = document.getElementById('galleryModal');
    const galleryModalImg = document.getElementById('galleryModalImg');
    const galleryModalTitle = document.getElementById('galleryModalTitle');
    const galleryModalDesc = document.getElementById('galleryModalDesc');
    const modalCloseButtons = document.querySelectorAll('.modal-close');

    // Filter
    if (galleryFilterTabs.length > 0) {
        galleryFilterTabs.forEach(tab => {
            tab.addEventListener('click', () => {
                galleryFilterTabs.forEach(t => t.classList.remove('active'));
                tab.classList.add('active');

                const filter = tab.getAttribute('data-filter');

                galleryCards.forEach(card => {
                    const category = card.getAttribute('data-category');
                    if (filter === 'all' || category === filter) {
                        card.style.display = 'block';
                    } else {
                        card.style.display = 'none';
                    }
                });
            });
        });
    }

    // Lightbox Open
    if (galleryCards.length > 0 && galleryModal) {
        galleryCards.forEach(card => {
            card.addEventListener('click', () => {
                const img = card.querySelector('.gallery-card-img');
                const title = card.getAttribute('data-title') || 'Indian Sign Language in Action';
                const desc = card.getAttribute('data-desc') || 'Representing visual expression and inclusive communication in India.';

                if (img) galleryModalImg.src = img.src;
                if (galleryModalTitle) galleryModalTitle.innerText = title;
                if (galleryModalDesc) galleryModalDesc.innerText = desc;

                openModal(galleryModal);
            });
        });
    }

    // ==========================================
    // 6. VIDEO PLAYER MODAL (YOUTUBE INTEGRATION)
    // ==========================================
    const videoCards = document.querySelectorAll('.video-card');
    const videoModal = document.getElementById('videoModal');
    const videoModalTitle = document.getElementById('videoModalTitle');
    const videoModalDesc = document.getElementById('videoModalDesc');
    const videoPlayerContainer = document.getElementById('videoPlayerContainer');

    if (videoCards.length > 0 && videoModal) {
        videoCards.forEach(card => {
            card.addEventListener('click', () => {
                const videoId = card.getAttribute('data-video-id');
                const title = card.getAttribute('data-title');
                const desc = card.getAttribute('data-desc');
                const duration = card.getAttribute('data-duration');
                const youtubeUrl = card.getAttribute('data-youtube-url') || `https://www.youtube.com/watch?v=${videoId}`;
                const channel = card.getAttribute('data-channel') || 'Indian Sign Language';

                if (videoModalTitle) videoModalTitle.innerText = title;
                if (videoModalDesc) videoModalDesc.innerText = desc;

                // Embed YouTube video player inside modal
                if (videoPlayerContainer) {
                    videoPlayerContainer.innerHTML = `
                        <div style="position:relative; width:100%; aspect-ratio:16/9; border-radius:14px; overflow:hidden; background:#000; box-shadow:0 12px 35px rgba(0,0,0,0.6);">
                            <iframe 
                                src="https://www.youtube-nocookie.com/embed/${videoId}?autoplay=1&rel=0" 
                                title="${title}" 
                                style="width:100%; height:100%; border:none; display:block;" 
                                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" 
                                allowfullscreen>
                            </iframe>
                        </div>
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:16px; flex-wrap:wrap; gap:12px;">
                            <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
                                <span style="background:rgba(239,68,68,0.15); color:#ef4444; border:1px solid rgba(239,68,68,0.3); padding:4px 12px; border-radius:9999px; font-size:0.75rem; font-weight:700;">▶ YouTube Video</span>
                                <span style="background:rgba(6,182,212,0.15); color:#22d3ee; border:1px solid rgba(6,182,212,0.3); padding:4px 12px; border-radius:9999px; font-size:0.75rem; font-weight:600;">${channel}</span>
                                <span style="background:rgba(255,255,255,0.08); color:#94a3b8; padding:4px 12px; border-radius:9999px; font-size:0.75rem;">Duration: ${duration}</span>
                            </div>
                            <a href="${youtubeUrl}" target="_blank" rel="noopener" class="btn btn-secondary" style="padding:6px 16px; font-size:0.85rem; display:inline-flex; align-items:center; gap:6px;">
                                <span>Open on YouTube</span>
                                <span>↗</span>
                            </a>
                        </div>
                    `;
                }

                openModal(videoModal);
            });
        });
    }

    // Modal Helper Functions
    function openModal(modal) {
        modal.classList.add('active');
        document.body.style.overflow = 'hidden';
    }

    function closeModal(modal) {
        modal.classList.remove('active');
        document.body.style.overflow = '';
        // If video modal is closed, clear iframe to stop audio/video immediately
        if (modal === videoModal && videoPlayerContainer) {
            videoPlayerContainer.innerHTML = '';
        }
    }

    modalCloseButtons.forEach(btn => {
        btn.addEventListener('click', (e) => {
            const modal = e.target.closest('.modal');
            if (modal) closeModal(modal);
        });
    });

    document.querySelectorAll('.modal').forEach(modal => {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                closeModal(modal);
            }
        });
    });

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            document.querySelectorAll('.modal.active').forEach(modal => {
                closeModal(modal);
            });
        }
    });

    // ==========================================
    // 7. BACK TO TOP BUTTON
    // ==========================================
    const backToTopBtn = document.getElementById('backToTopBtn');
    if (backToTopBtn) {
        backToTopBtn.addEventListener('click', () => {
            window.scrollTo({
                top: 0,
                behavior: 'smooth'
            });
        });
    }

});
