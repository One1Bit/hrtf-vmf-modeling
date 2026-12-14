
%% vMF CONTRIBUTIONS TO TWO PC1 CLUSTERS
%
% Goal:
% Determine how each vMF rank contributes to the difference
% between the mean PC1 curves of two subject clusters.
%
% No PCA fitting and no vMF reconstruction.
% Uses previously calculated rankScores.

clear; close all; clc;

%% SETTINGS

clusterFile = fullfile('results', ...
    'vmf_pc1_clustering_stability', ...
    'pc1_clustering_results.mat');

rankFile = fullfile('results', ...
    'vmf_component_rank_attribution', ...
    'rank_attribution.mat');

outDir = fullfile('results','vmf_two_clusters_simple');

% LOAD DATA

C = load(clusterFile);
R = load(rankFile);

% Match subjects between the two files.
[found,idx] = ismember(C.subjects(:),R.subjects(:));

assert(all(found),'Subjects do not match.');

% Two saved clusters.
clusters = C.clusterIDs(:);
[~,~,clusters] = unique(clusters);

assert(numel(unique(clusters))==2, ...
    'The clustering file must contain K=2.');

% Check that both files use the same frequencies.
freqHz = double(C.selectedFreqHz(:));

assert(numel(freqHz)==numel(R.selectedFreqHz), ...
    'Frequency counts do not match.');

assert(max(abs(freqHz-double(R.selectedFreqHz(:))))<1e-5, ...
    'Frequency grids do not match.');

% Previously calculated contribution of each vMF rank.
% Dimensions: subjects x frequencies x 10 ranks.
rankScores = double(R.rankScores(idx,:,:));

% Original subject-centered PC1 scores.
pc1Scores = double(R.originalScores(idx,:));

if isfield(C,'referencePC1')
    savedScores = double(C.referencePC1);

    assert(isequal(size(savedScores),size(pc1Scores)) && ...
        max(abs(savedScores(:)-pc1Scores(:)))<1e-5, ...
        'Clustering and rank scores do not match.');
end

nFreq = numel(freqHz);
nRanks = size(rankScores,3);

assert(nRanks==10);

n1 = sum(clusters==1);
n2 = sum(clusters==2);

fprintf('Cluster 1: %d subjects\n',n1);
fprintf('Cluster 2: %d subjects\n',n2);
fprintf('Frequencies: %d\n',nFreq);

% STEP 1: VERIFY THAT THE RANKS RECONSTRUCT PC1

% Sum all ten vMF contributions.
reconstructedPC1 = sum(rankScores,3);

relativeError = norm( ...
    reconstructedPC1(:)-pc1Scores(:)) / ...
    max(norm(pc1Scores(:)),eps);

fprintf('PC1 reconstruction error: %.3g\n',relativeError);

assert(relativeError<1e-3, ...
    'Rank contributions do not reconstruct PC1.');

% STEP 2: CALCULATE MEAN CONTRIBUTION IN EACH CLUSTER

% Dimensions: 2 clusters x frequencies x 10 ranks.
meanRank = zeros(2,nFreq,nRanks);

% Mean original PC1 curve of each cluster.
meanPC1 = zeros(2,nFreq);

for c = 1:2

    members = clusters==c;

    % Average contribution of each vMF rank.
    meanRank(c,:,:) = mean(rankScores(members,:,:),1);

    % Average total PC1 score.
    meanPC1(c,:) = mean(pc1Scores(members,:),1);

end

% STEP 3: DIFFERENCE BETWEEN THE TWO CLUSTERS

% Difference of mean rank contributions.
% Dimensions: frequencies x 10 ranks.
deltaByRank = reshape( ...
    meanRank(1,:,:) - meanRank(2,:,:), ...
    nFreq,nRanks);

% Total difference between mean PC1 curves.
deltaTotal = meanPC1(1,:) - meanPC1(2,:);

% Check: the sum of rank differences must equal
% the total PC1 difference.
reconstructedDelta = sum(deltaByRank,2).';

maxError = max(abs(reconstructedDelta-deltaTotal));

fprintf('Cluster difference reconstruction error: %.3g\n', ...
    maxError);

assert(maxError<1e-3, ...
    'Rank differences do not reconstruct cluster difference.');

% FIGURE 1: MEAN PC1 CURVES

figure('Color','w','Name','Mean PC1 curves');

semilogx(freqHz,meanPC1(1,:), ...
    'LineWidth',2);
hold on;

semilogx(freqHz,meanPC1(2,:), ...
    'LineWidth',2);

semilogx(freqHz,deltaTotal, ...
    'k','LineWidth',2);

yline(0,'k:');
grid on;

xlabel('Frequency (Hz)');
ylabel('Mean PC1 score');
title('Mean PC1 curves of the two clusters');

legend( ...
    sprintf('Cluster 1 (n=%d)',n1), ...
    sprintf('Cluster 2 (n=%d)',n2), ...
    'Difference (1 - 2)', ...
    'Location','best');

% FIGURE 2: MEAN CONTRIBUTION OF EACH vMF RANK

figure('Color','w', ...
    'Name','Mean vMF rank contributions', ...
    'Position',[100 50 1300 900]);

tiledlayout(5,2,'TileSpacing','compact');

for k = 1:nRanks

    nexttile;

    z1 = squeeze(meanRank(1,:,k));
    z2 = squeeze(meanRank(2,:,k));

    semilogx(freqHz,z1,'LineWidth',1.4);
    hold on;

    semilogx(freqHz,z2,'LineWidth',1.4);

    yline(0,'k:');
    grid on;

    xlabel('Frequency (Hz)');
    ylabel('Mean PC1 contribution');
    title(sprintf('vMF Rank %d',k));

    if k==1
        legend('Cluster 1','Cluster 2', ...
            'Location','best');
    end
end

% FIGURE 3: DIFFERENCE OF vMF CONTRIBUTIONS

% Rows = vMF ranks.
% Columns = frequencies.
% Red: contribution is larger in Cluster 1.
% Blue: contribution is larger in Cluster 2.

A = deltaByRank.';

X = repmat(freqHz.',nRanks,1);
Y = repmat((1:nRanks).',1,nFreq);

figure('Color','w','Name','vMF contribution differences');

surface(X,Y,zeros(size(X)),A, ...
    'FaceColor','interp', ...
    'EdgeColor','none');

view(2);
set(gca,'XScale','log','YDir','normal');

yticks(1:nRanks);
ylim([1 nRanks]);
xlim([freqHz(1) freqHz(end)]);

% Blue-white-red colormap.
cmap = interp1([0 0.5 1], ...
    [0.15 0.3 0.85; ...
     1.00 1.0 1.00; ...
     0.90 0.2 0.15], ...
    linspace(0,1,256));

colormap(cmap);

lim = max(abs(A(:)));
if lim>0
    clim([-lim lim]);
end

colorbar;
xlabel('Frequency (Hz)');
ylabel('vMF rank (sorted by pi)');
title('Mean PC1 contribution: Cluster 1 - Cluster 2');

%% SAVE ESSENTIAL RESULTS

if ~exist(outDir,'dir')
    mkdir(outDir);
end

save(fullfile(outDir,'two_cluster_contributions.mat'), ...
    'freqHz','meanRank','meanPC1', ...
    'deltaByRank','deltaTotal', ...
    'clusters','n1','n2', ...
    'relativeError','maxError');

fprintf('\nAnalysis completed.\n');
