%% vMF components -> 64 directions -> PCA + subject distance matrices
% Uses the existing K=10 fits; no refitting or re-normalizing selected components.
clear; close all; clc;

%% SETTINGS
components = [1 2 3];                 % exact ranks: 1, [1 3], [2 4 7], 1:10
freqAHz = 500;                     % single-frequency plots + comparison frequency A
freqBHz = 600;                     % comparison frequency B
frequenciesHz = [500 700 1000 1500 2000 2500 3000 3500 4000 5000 6000 8000 12000 13000 15000 18000]; % combined-frequency analysis
ear = 1;                          % 1 = left, 2 = right

%% LOAD MODELS AND RECONSTRUCT 64 SPATIAL VALUES
D = load(fullfile('resultsbackups','vmf_fixed_K=10_full.mat'), ...
    'allModels','subjectIDs','frequencies','dirs');
[dirs64,~,~] = fibonacci_sphere(64);
subjects = D.subjectIDs(:);
n = numel(subjects);
%%
[~,iA] = min(abs(D.frequencies(:)-freqAHz));
[~,iB] = min(abs(D.frequencies(:)-freqBHz));
[~,multiBins] = min(abs(D.frequencies(:)-frequenciesHz(:).'),[],1);
multiBins = unique(multiBins,'stable');
allBins = unique([iA iB multiBins],'stable');
usedHz = D.frequencies(multiBins);
fA = D.frequencies(iA);
fB = D.frequencies(iB);

% X64: subject x direction x frequency. Same scaling as the first-N dataset:
% model.scale * sum(selected weighted vMF components at 64 directions) /
% sum(ALL K weighted vMF components on the original fitting grid).
X64 = zeros(n,64,numel(allBins));
for s = 1:n
    for j = 1:numel(allBins)
        model = D.allModels{s,allBins(j),ear};
        [~,ord] = sort(model.pi(:),'descend');
        model.pi = model.pi(ord);
        model.mu = model.mu(ord,:);
        model.kappa = model.kappa(ord);

        V64 = componentValues(dirs64,model);
        Vfit = componentValues(D.dirs,model);
        X64(s,:,j) = (double(model.scale) * ...
            sum(V64(:,components),2) / sum(Vfit(:))).';
    end
end

A = X64(:,:,find(allBins == iA,1));
B = X64(:,:,find(allBins == iB,1));
idxMulti = arrayfun(@(bin) find(allBins == bin,1),multiBins);
Xmulti = X64(:,:,idxMulti);                 % subjects x 64 directions x frequencies
Xconcat = reshape(Xmulti,n,[]);             % subjects x (64 * numFrequencies)

highlight = unique(round(linspace(1,n,min(8,n))));
clr = lines(numel(highlight));
ticks = unique(round(linspace(1,n,min(9,n))));
compLabel = mat2str(components);

%% 1 — PCA: ONE FREQUENCY (96 SUBJECTS x 64 DIRECTIONS)
[~,score1,~,~,var1] = pca(A);
figure('Color','w','Name','1 - PCA at one frequency');
scatter(score1(:,1),score1(:,2),25,[.7 .7 .7],'filled'); hold on;
for h = 1:numel(highlight)
    s = highlight(h);
    scatter(score1(s,1),score1(s,2),58,clr(h,:),'filled');
    text(score1(s,1),score1(s,2),sprintf(' S%d',subjects(s)),'FontSize',9);
end
grid on; axis equal;
xlabel(sprintf('PC1 (%.1f%%)',var1(1)));
ylabel(sprintf('PC2 (%.1f%%)',var1(2)));
title(sprintf('PCA | %.1f Hz | ear %d | components %s | %d subjects', ...
    fA,ear,compLabel,n));

%% 2 — JOINT PCA: SAME SUBJECT CONNECTED ACROSS TWO FREQUENCIES
[~,score2,~,~,var2] = pca([A; B]);
PA = score2(1:n,1:2);
PB = score2(n+1:end,1:2);
figure('Color','w','Name','2 - PCA across two frequencies'); hold on;
for s = 1:n
    plot([PA(s,1) PB(s,1)],[PA(s,2) PB(s,2)],'-', ...
        'Color',[.84 .84 .84],'LineWidth',.6);
end
scatter(PA(:,1),PA(:,2),19,[.65 .65 .65],'filled');
scatter(PB(:,1),PB(:,2),19,[.65 .65 .65]);
for h = 1:numel(highlight)
    s = highlight(h);
    plot([PA(s,1) PB(s,1)],[PA(s,2) PB(s,2)],'-', ...
        'Color',clr(h,:),'LineWidth',1.7);
    scatter(PA(s,1),PA(s,2),56,clr(h,:),'filled');
    scatter(PB(s,1),PB(s,2),56,clr(h,:),'LineWidth',1.4);
    text(PA(s,1),PA(s,2),sprintf(' S%d',subjects(s)),'FontSize',8);
end
hA = scatter(nan,nan,38,'k','filled');
hB = scatter(nan,nan,38,'k');
legend([hA hB],{sprintf('%.1f Hz',fA),sprintf('%.1f Hz',fB)}, ...
    'Location','best');
grid on; axis equal;
xlabel(sprintf('PC1 (%.1f%%)',var2(1)));
ylabel(sprintf('PC2 (%.1f%%)',var2(2)));
title(sprintf('Joint PCA | %.1f vs %.1f Hz | components %s',fA,fB,compLabel));

%% 3 — CROSS-FREQUENCY EUCLIDEAN DISTANCE (DESCRIPTIVE MATCHING TEST)
distances = pdist2(A,B,'euclidean');
[~,nearest] = min(distances,[],2);
top1 = 100 * mean(nearest == (1:n)');
figure('Color','w','Name','3 - Cross-frequency distances');
imagesc(distances); axis image; colorbar; colormap(parula);
xticks(ticks); yticks(ticks);
xticklabels(string(subjects(ticks))); yticklabels(string(subjects(ticks)));
xlabel(sprintf('Subject ID at %.1f Hz',fB));
ylabel(sprintf('Subject ID at %.1f Hz',fA));
title(sprintf('Cross-frequency Euclidean | %s | top-1 %.1f%%',compLabel,top1));

%% 4 — SAME-FREQUENCY EUCLIDEAN DISTANCE
sameFreqDistances = pdist2(A,A,'euclidean');
figure('Color','w','Name','4 - Same-frequency distances');
imagesc(sameFreqDistances); axis image; colorbar; colormap(parula);
xticks(ticks); yticks(ticks);
xticklabels(string(subjects(ticks))); yticklabels(string(subjects(ticks)));
xlabel(sprintf('Subject ID at %.1f Hz',fA));
ylabel(sprintf('Subject ID at %.1f Hz',fA));
title(sprintf('Same-frequency Euclidean | %.1f Hz | components %s',fA,compLabel));

%% 5 — MULTI-FREQUENCY PCA: CONCATENATED 64-D FEATURES
% Z-score each (frequency, direction) feature across subjects.
featureMean = mean(Xconcat,1);
featureStd = std(Xconcat,0,1);
featureStd(featureStd < 1e-12) = 1;
Xz = (Xconcat-featureMean)./featureStd;
[~,scoreMulti,~,~,varMulti] = pca(Xz);
figure('Color','w','Name','5 - Multi-frequency PCA');
scatter(scoreMulti(:,1),scoreMulti(:,2),25,[.7 .7 .7],'filled'); hold on;
for h = 1:numel(highlight)
    s = highlight(h);
    scatter(scoreMulti(s,1),scoreMulti(s,2),58,clr(h,:),'filled');
    text(scoreMulti(s,1),scoreMulti(s,2),sprintf(' S%d',subjects(s)),'FontSize',9);
end
grid on; axis equal;
xlabel(sprintf('PC1 (%.1f%%)',varMulti(1)));
ylabel(sprintf('PC2 (%.1f%%)',varMulti(2)));
title(sprintf('Multi-frequency PCA | %d bins, %d features | components %s', ...
    numel(multiBins),size(Xconcat,2),compLabel));

%% 6 — MULTI-FREQUENCY STANDARDIZED EUCLIDEAN DISTANCE
D_euclidean = pdist2(Xz,Xz,'euclidean');
figure('Color','w','Name','6 - Multi-frequency Euclidean distances');
imagesc(D_euclidean); axis image; colorbar; colormap(parula);
xticks(ticks); yticks(ticks);
xticklabels(string(subjects(ticks))); yticklabels(string(subjects(ticks)));
xlabel('Subject ID'); ylabel('Subject ID');
title(sprintf('Concatenated standardized Euclidean | %d frequencies | components %s', ...
    numel(multiBins),compLabel));

%% 7 — MULTI-FREQUENCY JENSEN-SHANNON DISTANCE
% Compare normalized SPATIAL MAGNITUDE distributions at matching frequencies.
% Average the square-root JS divergence (JS distance) across frequencies.
D_JS = zeros(n,n);
for j = 1:numel(multiBins)
    P = max(Xmulti(:,:,j),0);
    P = P ./ max(sum(P,2),eps);
    for s = 1:n
        p = P(s,:);
        m = (p+P)/2;
        kl1 = sum(p .* log(max(p,realmin)./max(m,realmin)),2);
        kl2 = sum(P .* log(max(P,realmin)./max(m,realmin)),2);
        D_JS(s,:) = D_JS(s,:) + sqrt(max((kl1+kl2)/2,0)).';
    end
end
D_JS = D_JS/numel(multiBins);
D_JS = (D_JS+D_JS.')/2;       % remove floating-point asymmetry
D_JS(1:n+1:end) = 0;
figure('Color','w','Name','7 - Multi-frequency Jensen-Shannon distances');
imagesc(D_JS); axis image; colorbar; colormap(parula);
xticks(ticks); yticks(ticks);
xticklabels(string(subjects(ticks))); yticklabels(string(subjects(ticks)));
xlabel('Subject ID'); ylabel('Subject ID');
title(sprintf('Mean JS spatial distance | %d frequencies | components %s', ...
    numel(multiBins),compLabel));

fprintf('Components %s | Ear %d | Subjects %d\n',compLabel,ear,n);
fprintf('Single frequencies: %.1f and %.1f Hz | cross-frequency top-1: %.1f%%\n',fA,fB,top1);
fprintf('Combined frequencies (Hz): %s\n',mat2str(usedHz(:).',6));
fprintf('Concatenated feature matrix: %d x %d\n',size(Xconcat));

%% 8 — MEAN INTER-SUBJECT JS DISTANCE VS FREQUENCY

%At which frequencies do the spatial shapes of HRTFs differ more significantly 
% among different subjects, and how does this depend on the number of components?

Ns = [1 2 3 4 5 6 7 8 9 10];
targetHz = logspace(log10(200), log10(16000), 64);

[~,jsBins] = min(abs(D.frequencies(:) - targetHz), [], 1);
jsBins = unique(jsBins, 'stable');
jsHz = D.frequencies(jsBins);

meanJS = zeros(numel(jsBins), numel(Ns));

for f = 1:numel(jsBins)

    P = zeros(n,64,numel(Ns));

    for s = 1:n
        model = D.allModels{s,jsBins(f),ear};

        [~,ord] = sort(model.pi(:),'descend');
        model.pi = model.pi(ord);
        model.mu = model.mu(ord,:);
        model.kappa = model.kappa(ord);

        V = cumsum(componentValues(dirs64,model),2);

        for q = 1:numel(Ns)
            p = V(:,Ns(q));
            P(s,:,q) = (p / sum(p)).';
        end
    end

    % Mean JS distance over all distinct subject pairs
    for q = 1:numel(Ns)
        Q = P(:,:,q);
        total = 0;

        for s = 1:n-1
            p = Q(s,:);
            R = Q(s+1:end,:);
            m = (p + R)/2;

            js = 0.5 * ( ...
                sum(p .* log(max(p,realmin)./max(m,realmin)),2) + ...
                sum(R .* log(max(R,realmin)./max(m,realmin)),2));

            total = total + sum(sqrt(max(js,0)));
        end

        meanJS(f,q) = total / (n*(n-1)/2);
    end
end

figure('Color','w','Name','8 - JS distance vs frequency');
semilogx(jsHz,meanJS,'LineWidth',1.5);
grid on;
xlabel('Frequency (Hz)');
ylabel('Mean inter-subject JS distance');
legend(compose('N = %d',Ns),'Location','best');
title('Spatial directivity differences across subjects');

%% LOCAL FUNCTION
function V = componentValues(dirs,model)
    k = double(model.kappa(:).');
    w = double(model.pi(:).');
    logC = -log(4*pi)*ones(size(k));
    mid = k >= 1e-8 & k < 50;
    large = k >= 50;
    logC(mid) = log(k(mid))-log(4*pi)-log(sinh(k(mid)));
    logC(large) = log(k(large))-log(4*pi)-(k(large)-log(2));
    V = exp((double(dirs)*double(model.mu).').*k + ...
        log(max(w,realmin)) + logC);
end
