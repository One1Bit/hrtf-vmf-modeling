%% SUBJECT-MEAN-CENTERED PCA: FIXED PC1 WEIGHTS ACROSS FREQUENCIES
% Data: vMF reconstruction (first selected components of existing K=10 fits)
%       on 64 fixed directions, for 96 subjects and all selected frequencies.
%
% At EACH frequency and direction, subtract the mean across subjects.
% Fit ONE PCA basis on all centered observations (subject x frequency).
% Project using the SAME PC1 weights at EVERY frequency.
%
% Saves PC1 scores, fixed PCA weights, per-frequency HRTF means, and the
% reconstructed HRTFs for later clustering and vMF-component ablation.
% Displays two figures, but does not save images.
clear; close all; clc;

%% SETTINGS
components  = 1:10;      % Ranked components from each fixed K=10 model
ear         = 1;         % 1=left, 2=right
freqStride  = 1;         % 1=all positive frequency bins; 8=quick preview
featureMode = 'raw';     % 'raw' magnitude or 'shape' (sum-normalized)

modelFile = fullfile('resultsbackups','vmf_fixed_K=10_full.mat');
outDir    = fullfile('results','vmf_subject_centered_pca');
if ~exist(outDir,'dir'), mkdir(outDir); end
outFile = fullfile(outDir,'subject_centered_pca.mat');

% RECONSTRUCT HRTFs ON 64 COMMON DIRECTIONS
D = load(modelFile,'allModels','subjectIDs','frequencies','dirs');

[dirs64,~,~] = fibonacci_sphere(64);
subjects = D.subjectIDs(:);
positiveBins = find(D.frequencies(:)>0);
freqIdx = positiveBins(1:freqStride:end);
freqHz = double(D.frequencies(freqIdx));
freqHz = freqHz(:);

n = numel(subjects);
p = size(dirs64,1);
F = numel(freqIdx);
nFit = size(D.dirs,1);
allDirs = [double(D.dirs); double(dirs64)];

X = zeros(n,p,F,'single');  % subject x spatial direction x frequency
for j = 1:F
    for s = 1:n
        m = D.allModels{s,freqIdx(j),ear};
        [~,order] = sort(m.pi(:),'descend');
        m.pi = m.pi(order);
        m.mu = m.mu(order,:);
        m.kappa = m.kappa(order);

        V = componentValues(allDirs,m);
        denominator = sum(V(1:nFit,:),'all'); % ALL K=10 on original grid
        x = double(m.scale)*sum(V(nFit+1:end,components),2)/denominator;
        if strcmpi(featureMode,'shape')
            x = x/max(sum(x),eps);
        end
        X(s,:,j) = single(x);
    end
    if mod(j,100)==0 || j==F
        fprintf('Reconstructed %d / %d frequencies\n',j,F);
    end
end
clear D V allDirs;

% CENTER AT EACH FREQUENCY BY THE MEAN ACROSS SUBJECTS
% meanHRTF: 1 x 64 x F, one distinct spatial mean for each frequency.
meanHRTF = mean(X,1);
Xcentered = bsxfun(@minus,X,meanHRTF);

% FIT PCA JUST ONCE: ALL CENTERED SUBJECT-FREQUENCY OBSERVATIONS
% (96*F) observations, each with the same 64 spatial features.
Xpool = double(reshape(permute(Xcentered,[1 3 2]),n*F,p));
C = Xpool.'*Xpool;
C = (C+C.')/2;
[V,eigValues] = eig(C,'vector');
[eigValues,idx] = sort(max(real(eigValues),0),'descend');
pc1Weights = real(V(:,idx(1)));          % 64 x 1, fixed for all frequencies
[~,largest] = max(abs(pc1Weights));
if pc1Weights(largest)<0, pc1Weights = -pc1Weights; end
pc1ExplainedPercent = 100*eigValues(1)/sum(eigValues);

% PROJECT ALL OBSERVATIONS ON THE SAME PC1 AXIS
pc1Scores = reshape(Xpool*pc1Weights,n,F);    % subjects x frequencies
pc1Std = std(pc1Scores,0,1).';                 % spread of subjects per freq

% Fraction of subject-to-subject variance on the fixed PC1 at each freq.
fixedPC1VariancePercent = zeros(F,1);
for j = 1:F
    A = double(Xcentered(:,:,j));
    fixedPC1VariancePercent(j) = ...
        100*sum(pc1Scores(:,j).^2)/max(sum(A(:).^2),realmin);
end
clear Xpool Xcentered C V eigValues idx;

% SAVE ANALYSIS FOR CLUSTERING AND COMPONENT-ABLATION EXPERIMENTS
% X is stored in single precision (~50 MB for 96 x 64 x 2048), saving
% reconstruction time in follow-up experiments. The original K=10 models
% are still required to isolate or remove individual vMF components.
save(outFile,'subjects','freqHz','freqIdx','dirs64','components', ...
    'ear','freqStride','featureMode','pc1Scores','pc1Weights', ...
    'pc1ExplainedPercent','pc1Std','fixedPC1VariancePercent', ...
    'meanHRTF','X','-v7.3');
fprintf('\nFixed PC1 explained variance: %.2f%%\n',pc1ExplainedPercent);
fprintf('Saved PCA results to %s\n',outFile);
fprintf('Dimensions: scores %d x %d, weights %d x 1\n',n,F,p);

% FIGURE 1: SUBJECT-MEAN-CENTERED PC1 SCORES VS FREQUENCY
h1 = figure('Color','w','Name','Subject-centered PC1 vs frequency');
hold on;
semilogx(freqHz,pc1Scores.','Color',[.83 .83 .83], ...
    'LineWidth',.45,'HandleVisibility','off');
highlighted = unique(round(linspace(1,n,min(6,n))));
palette = lines(numel(highlighted));
h = gobjects(numel(highlighted),1);
for q = 1:numel(highlighted)
    s = highlighted(q);
    h(q) = semilogx(freqHz,pc1Scores(s,:),'Color',palette(q,:), ...
        'LineWidth',1.4);
end
yline(0,'k:','HandleVisibility','off');
grid on;
xlabel('Frequency (Hz)');
ylabel('PC1 score (subject-mean-centered)');
title(sprintf('Fixed PCA weights across frequencies | PC1 %.1f%%', ...
    pc1ExplainedPercent));
legend(h,compose('Subject %d',subjects(highlighted)),'Location','best');

% FIGURE 2: BETWEEN-SUBJECT DISPERSION ALONG FIXED PC1
h2 = figure('Color','w','Name','PC1 subject dispersion vs frequency');
semilogx(freqHz,pc1Std,'LineWidth',1.5);
grid on;
xlabel('Frequency (Hz)');
ylabel('STD across subjects of PC1 score');
title('Between-subject variation along fixed PC1');

% FIGURE 3: PC1 EXPLAINED VARIANCE AT EACH FREQUENCY
figure('Color','w','Name','PC1 explained variance vs frequency');

semilogx(freqHz, fixedPC1VariancePercent, ...
    'LineWidth',1.5);

hold on;
yline(pc1ExplainedPercent,'r--', ...
    sprintf('Pooled PC1: %.1f%%',pc1ExplainedPercent), ...
    'LineWidth',1.3);

grid on;
xlabel('Frequency (Hz)');
ylabel('Explained variance (%)');
title('Variance explained by fixed PC1 at each frequency');
ylim([0 100]);

% Print selected frequencies
testHz = [250 500 1000 2000 4000 8000 12000 16000];

fprintf('\nPC1 explained variance by frequency:\n');
for f = testHz
    [~,idx] = min(abs(freqHz-f));
    fprintf('%7.0f Hz : %6.2f%%\n', ...
        freqHz(idx),fixedPC1VariancePercent(idx));
end


%% LOCAL FUNCTION
function V = componentValues(dirs,model)
    k = double(model.kappa(:).');
    weights = double(model.pi(:).');
    logC = -log(4*pi)*ones(size(k));
    mid = k>=1e-8 & k<50;
    large = k>=50;
    logC(mid) = log(k(mid))-log(4*pi)-log(sinh(k(mid)));
    logC(large) = log(k(large))-log(4*pi)-(k(large)-log(2));
    V = exp((double(dirs)*double(model.mu).').*k + ...
        log(max(weights,realmin))+logC);
end
