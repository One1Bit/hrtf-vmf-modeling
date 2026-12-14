clear;
close all;
clc;

%% ===== DATASET FILES =====

% Mac
dataDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/HUTUBS/HRIRs';

% ISPL server
% dataDir = '/nas/home/mstepanov/HUTUBS/HRIRs';

files = dir(fullfile(dataDir, 'pp*_HRIRs_measured.sofa'));

ids = arrayfun(@(x) sscanf(x.name, 'pp%d_'), files);
[ids, idx] = sort(ids);
files = files(idx);

% 4 subjects for testing; Inf for all subjects 96 - max
nSubjectsToProcess = 96;

nSubjects = min(nSubjectsToProcess, numel(files));
files = files(1:nSubjects);
ids = ids(1:nSubjects);

%% ===== SETTINGS =====

buildSHDataset = true;

% FFT
Nfft = 4096;
Nhalf = Nfft/2 + 1;

% Spherical harmonics
L = 16;

% Frequency selection
kStep = 1;  % 800 for quick testing; 50 for the full experiment
freqBins = unique([2:kStep:Nhalf, Nhalf]);
nFreqSelected = numel(freqBins);


% K mode ++++++++++++++++++++++++++++++
Kmode = "fixed";   % "adaptive" or "fixed"
KGlobal = 1;

% Adaptive K
K_list = 7:15;

% vMF fitting parameters
params.emMaxIter = 200;
params.emTol = 1e-7;
params.maxKappa = 120;
params.minKappa = 1e-4;
params.minComponentWeight = 1e-5;
params.initKappa = 12;
params.initMinSepDeg = 18;
params.reinitMinSepDeg = 12;


% ===== SPATIAL GRID =====

[dirs, az, el] = fibonacci_sphere(1000);

Y_grid = real_sh_matrix(L, az, el);

%% ===== CREATE SH MAGNITUDE DATASET =====

if buildSHDataset

    vmfFile = fullfile('resultsbackups', 'vmf_fixed_K=1_full.mat');
    shFile  = fullfile('resultsbackups', 'sh_magnitude_L16_full.mat');

    % Load metadata to ensure alignment with the K=1 dataset
    D = load(vmfFile, 'subjectIDs', 'freqBins', 'Nfft', 'L');

    assert(isequal(ids(:), D.subjectIDs(:)), 'Subject mismatch.');
    assert(isequal(freqBins(:), D.freqBins(:)), 'Frequency mismatch.');
    assert(Nfft == D.Nfft && L == D.L, 'Settings mismatch.');

    nSH = (L + 1)^2;

    % Subjects x frequencies x ears x SH coefficients
    shCoeffs = zeros(nSubjects, nFreqSelected, 2, nSH, 'single');

    % SH projection matrix for the magnitude maps
    shProjector = pinv(Y_grid);

    for s = 1:nSubjects

        sofa = SOFAload(fullfile(dataDir, files(s).name));
        fs = double(sofa.Data.SamplingRate);

        if s == 1
            fsRef = fs;
        else
            assert(abs(fs - fsRef) < 1e-6, 'Sampling rate mismatch.');
        end

        azMeasured = deg2rad(sofa.SourcePosition(:,1));
        elMeasured = deg2rad(sofa.SourcePosition(:,2));

        Y = real_sh_matrix(L, azMeasured, elMeasured);

        for e = 1:2

            h = squeeze(sofa.Data.IR(:,e,:));
            H = fft(h, Nfft, 2);

            % Complex SH interpolation (same as vMF fitting)
            coeff = Y \ H(:,freqBins);

            % Spatial magnitude on the Fibonacci grid
            M = abs(Y_grid * coeff);

            % SH coefficients of the magnitude
            coeffMag = shProjector * M;

            shCoeffs(s,:,e,:) = reshape( ...
                single(coeffMag.'), [1, nFreqSelected, 1, nSH]);

        end

        fprintf('SH subject %d/%d completed\n', s, nSubjects);

    end

    subjectIDs = ids(:);
    frequencies = (freqBins - 1) * fsRef / Nfft;

    save(shFile, 'shCoeffs', 'subjectIDs', 'frequencies', ...
        'freqBins', 'Nfft', 'L', '-v7.3');

    fprintf('Saved SH dataset: %s\n', shFile);

    return;  % Skip the vMF fitting sections

end


%% ===== OUTPUT =====

outDir = 'results';

if ~exist(outDir, 'dir')
    mkdir(outDir);
end

if Kmode == "adaptive"
    datasetFile = fullfile(outDir, 'vmf_adaptive_K.mat');
else
    datasetFile = fullfile(outDir, 'vmf_fixed_K.mat');
end

% subject x frequency x ear
allModels = cell(nSubjects, nFreqSelected, 2);

%% ===== FIXED K =====

if Kmode == "fixed"

    adaptiveFile = fullfile( ...
        'results', 'vmf_adaptive_K.mat');

    adaptiveData = load(adaptiveFile, ...
        'allModels', 'subjectIDs', 'freqBins', 'frequencies');

    assert(all(~cellfun(@isempty, adaptiveData.allModels(:))), ...
        'Adaptive dataset contains empty models.');

    adaptiveK = cellfun(@(m) m.K, adaptiveData.allModels);

    KfixedByFreqEar = reshape( ...
        round(median(adaptiveK, 1)), ...
        size(adaptiveK,2), size(adaptiveK,3));

    % Must use the same frequency grid
    assert(isequal(adaptiveData.freqBins(:), freqBins(:)), ...
        'Adaptive dataset uses different frequency bins.');

end


%% ===== PROCESS SUBJECTS =====

tic

for i = 1:nSubjects

    subjectID = ids(i);
    subjectTime = tic;

    % Load one subject
    sofa = SOFAload(fullfile(dataDir, files(i).name));

    fs = sofa.Data.SamplingRate;

    % SH basis for measured directions
    azMeasured = deg2rad(sofa.SourcePosition(:,1));
    elMeasured = deg2rad(sofa.SourcePosition(:,2));

    Y = real_sh_matrix(L, azMeasured, elMeasured);

    % FFT -> SH coefficients at selected frequencies
    coeff = cell(1, 2);

    for e = 1:2

        h = squeeze(sofa.Data.IR(:,e,:));
        H = fft(h, Nfft, 2);

        coeff{e} = Y \ H(:,freqBins);

    end

    % vMF models: frequency x ear
    models = cell(nFreqSelected, 2);

    for j = 1:nFreqSelected

        for e = 1:2

            % SH -> spatial magnitude map
            M = abs(Y_grid * coeff{e}(:,j));
            
            if Kmode == "adaptive"
            
                % ===== Adaptive K =====
                result = selectVMF_K(dirs, M, K_list, params);
            
                model = result.modelBest;
                model.K = result.Kbest;
                model.scale = result.scale;
                model.rmseDB = result.rmseDB;
            
            else
            
                % ===== Fixed K =====
                %Ktarget = KfixedByFreqEar(j,e);
            
                scale = sum(M);
                pTrue = M / scale;
            
                %model = fitWeightedVMFMixtureOnGrid( ...
                %    dirs, pTrue, Ktarget, params);

                model = fitWeightedVMFMixtureOnGrid( ...
                    dirs, pTrue, KGlobal, params);
            
                %model.K = Ktarget;
                model.K = KGlobal;
                model.scale = scale;
            
                % RMSE only for control / visualization
                pRec = reconstructVMFMixturePDF(dirs, model);
                Mrec = scale * pRec;
            
                model.rmseDB = sqrt(mean( ...
                    (20*log10(M + 1e-8) - ...
                     20*log10(Mrec + 1e-8)).^2));
            
            end
            
            models{j,e} = model;

        end  % ear

    end  % frequency

    % Store this subject
    allModels(i,:,:) = reshape(models, [1, nFreqSelected, 2]);

    fprintf('Subject %d completed in %.1f s\n', ...
        subjectID, toc(subjectTime));

end  % subject

fprintf('Total time: %.1f s\n', toc);

%% ===== SAVE DATASET =====

subjectIDs = ids(:);
frequencies = (freqBins - 1) * fs / Nfft;

save(datasetFile, ...
    'allModels', ...
    'subjectIDs', ...
    'frequencies', ...
    'freqBins', ...
    'Nfft', ...
    'L', ...
    'dirs', ...
    'Kmode', ...
    '-v7.3');

fprintf('Saved: %s\n', datasetFile);

%% ===== VISUALIZATION =====


% subjectID    : real HUTUBS subject ID, e.g. 1, 25, 96
% freqIdx      : index in frequencies/freqBins arrays
% ear          : 1/'L' for left, 2/'R' for right

%datasetFile = fullfile('results', 'vmf_adaptive', 'vmf_adaptive.mat');
%dataDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/HUTUBS/HRIRs';


D = load(datasetFile, 'frequencies');

%% Show frequency index and corresponding frequency in Hz
disp(table((1:numel(D.frequencies))', D.frequencies(:), ...
    'VariableNames', {'freqIdx', 'Frequency_Hz'}));

% Select what to visualize
subjectID = 1;
freqIdx = 1000;
ear = 'L';

visualize_vMF_HRTF(dataDir, datasetFile, subjectID, freqIdx, ear);




%% ===== LOAD FIXED DATA =====

fixedData = load(fullfile('results', 'vmf_fixed_K.mat'));

referenceSubjectID = fixedData.subjectIDs(1);

% ===== ALIGN REFERENCE ACROSS FREQUENCY =====

freqAlignment = alignVMFAcrossFrequency(fixedData, referenceSubjectID);

%% ===== CHECK FREQUENCY ALIGNMENT =====

testEar = 1;

refIdx = find( ...
    fixedData.subjectIDs == referenceSubjectID, 1);

nFreq = numel(fixedData.frequencies);

naiveMean = nan(nFreq,1);

for j = 2:nFreq

    prevModel = fixedData.allModels{refIdx,j-1,testEar};
    currModel = fixedData.allModels{refIdx,j,testEar};

    % Before alignment:
    % simply assume component k corresponds to component k
    Kcommon = min(prevModel.K, currModel.K);

    dots = sum( ...
        prevModel.mu(1:Kcommon,:) .* ...
        currModel.mu(1:Kcommon,:), ...
        2);

    dots = max(-1, min(1, dots));

    naiveMean(j) = mean(acosd(dots));

end

matchedMean = ...
    freqAlignment.meanMatchAngle(:,testEar);

figure('Color','w');

plot(fixedData.frequencies, naiveMean, ...
    'DisplayName','Same index');

hold on;

plot(fixedData.frequencies, matchedMean, ...
    'DisplayName','Frequency aligned');

grid on;

xlabel('Frequency (Hz)');
ylabel('Mean angular distance (deg)');

legend('Location','best');

title(sprintf( ...
    'Frequency alignment | Subject %d | Ear %d', ...
    referenceSubjectID, testEar));
%% ===== VISUAL CHECK OF FREQUENCY ALIGNMENT =====

% Select frequency manually

targetFreqHz = 15000;   % desired frequency

[~, testFreqIdx] = min( ...
    abs(fixedData.frequencies - targetFreqHz));

% We need a previous frequency for comparison
assert(testFreqIdx > 1, ...
    'Selected frequency must not be the first bin.');

prevIdx = testFreqIdx - 1;
currIdx = testFreqIdx;

fprintf('Selected pair: %.1f Hz -> %.1f Hz\n', ...
    fixedData.frequencies(prevIdx), ...
    fixedData.frequencies(currIdx));

prevIdx = testFreqIdx - 1;
currIdx = testFreqIdx;

prevModel = fixedData.allModels{ ...
    refIdx, prevIdx, testEar};

currModel = fixedData.allModels{ ...
    refIdx, currIdx, testEar};

parent = ...
    freqAlignment.parentComponent{currIdx,testEar};

prevTracks = ...
    freqAlignment.trackID{prevIdx,testEar};

currTracks = ...
    freqAlignment.trackID{currIdx,testEar};

fprintf('\nFrequency alignment visual test:\n');
fprintf('%.1f Hz -> %.1f Hz\n', ...
    fixedData.frequencies(prevIdx), ...
    fixedData.frequencies(currIdx));

fprintf('Same-index mean: %.2f deg\n', ...
    naiveMean(currIdx));

fprintf('Aligned mean:    %.2f deg\n', ...
    matchedMean(currIdx));


% Sphere

[xs, ys, zs] = sphere(50);

figure('Color','w');

t = tiledlayout(1,2, ...
    'TileSpacing','compact');

% ===== BEFORE =====

ax1 = nexttile(t);
hold(ax1,'on');

surf(ax1, xs, ys, zs, ...
    'FaceColor',[0.9 0.9 0.9], ...
    'FaceAlpha',0.08, ...
    'EdgeAlpha',0.08);

Kprev = prevModel.K;
Kcurr = currModel.K;

colorsBefore = hsv(max(Kprev,Kcurr));

% Previous frequency = circles
for k = 1:Kprev

    c = colorsBefore(k,:);

    plot3(ax1, ...
        prevModel.mu(k,1), ...
        prevModel.mu(k,2), ...
        prevModel.mu(k,3), ...
        'o', ...
        'MarkerSize',9, ...
        'MarkerFaceColor',c, ...
        'MarkerEdgeColor',c);

end

% Current frequency = crosses
for k = 1:Kcurr

    c = colorsBefore(k,:);

    plot3(ax1, ...
        currModel.mu(k,1), ...
        currModel.mu(k,2), ...
        currModel.mu(k,3), ...
        'x', ...
        'MarkerSize',11, ...
        'LineWidth',2, ...
        'Color',c);

end

% Naive k -> k connections
for k = 1:min(Kprev,Kcurr)

    c = colorsBefore(k,:);

    plot3(ax1, ...
        [prevModel.mu(k,1), currModel.mu(k,1)], ...
        [prevModel.mu(k,2), currModel.mu(k,2)], ...
        [prevModel.mu(k,3), currModel.mu(k,3)], ...
        '-', ...
        'Color',c);

end

axis(ax1,'equal');
axis(ax1,[-1 1 -1 1 -1 1]);

grid(ax1,'on');
view(ax1,35,20);

xlabel(ax1,'x');
ylabel(ax1,'y');
zlabel(ax1,'z');

title(ax1, sprintf( ...
    'Before | same index | %.1f°', ...
    naiveMean(currIdx)));


% ===== AFTER =====

ax2 = nexttile(t);
hold(ax2,'on');

surf(ax2, xs, ys, zs, ...
    'FaceColor',[0.9 0.9 0.9], ...
    'FaceAlpha',0.08, ...
    'EdgeAlpha',0.08);

allTracks = unique([prevTracks; currTracks]);

trackColors = hsv(numel(allTracks));

% Previous frequency
for k = 1:Kprev

    track = prevTracks(k);

    cIdx = find(allTracks == track);
    c = trackColors(cIdx,:);

    plot3(ax2, ...
        prevModel.mu(k,1), ...
        prevModel.mu(k,2), ...
        prevModel.mu(k,3), ...
        'o', ...
        'MarkerSize',9, ...
        'MarkerFaceColor',c, ...
        'MarkerEdgeColor',c);

end

% Current frequency
for k = 1:Kcurr

    track = currTracks(k);

    cIdx = find(allTracks == track);
    c = trackColors(cIdx,:);

    plot3(ax2, ...
        currModel.mu(k,1), ...
        currModel.mu(k,2), ...
        currModel.mu(k,3), ...
        'x', ...
        'MarkerSize',11, ...
        'LineWidth',2, ...
        'Color',c);

end

% Actual matched connections
for currK = 1:Kcurr

    prevK = parent(currK);

    if ~isnan(prevK)

        track = currTracks(currK);

        cIdx = find(allTracks == track);
        c = trackColors(cIdx,:);

        plot3(ax2, ...
            [prevModel.mu(prevK,1), currModel.mu(currK,1)], ...
            [prevModel.mu(prevK,2), currModel.mu(currK,2)], ...
            [prevModel.mu(prevK,3), currModel.mu(currK,3)], ...
            '-', ...
            'Color',c, ...
            'LineWidth',1.5);

    end
end

axis(ax2,'equal');
axis(ax2,[-1 1 -1 1 -1 1]);

grid(ax2,'on');
view(ax2,35,20);

xlabel(ax2,'x');
ylabel(ax2,'y');
zlabel(ax2,'z');

title(ax2, sprintf( ...
    'After | tracked | %.1f°', ...
    matchedMean(currIdx)));

sgtitle(t, sprintf( ...
    'Frequency alignment | Subject %d | %.1f -> %.1f Hz | Ear %d', ...
    referenceSubjectID, ...
    fixedData.frequencies(prevIdx), ...
    fixedData.frequencies(currIdx), ...
    testEar));

%% ===== APPLY FREQUENCY ORDERING =====

[freqAlignedData, freqAlignment] = ...
    applyFrequencyOrdering( ...
        fixedData, ...
        freqAlignment, ...
        referenceSubjectID);

% ===== CHECK APPLIED FREQUENCY ORDERING =====

e = 1;

changed = false(numel(fixedData.frequencies),1);

for j = 1:numel(fixedData.frequencies)

    ord = freqAlignment.order{j,e};

    changed(j) = ~isequal( ...
        ord(:), ...
        (1:numel(ord)).');

end

fprintf('Frequency bins with changed ordering: %d / %d\n', ...
    sum(changed), numel(changed));

j = testFreqIdx;
e = testEar;

disp('Original track IDs:');
disp(freqAlignment.trackID{j,e}.');

disp('Sorted track IDs:');
disp(freqAlignment.trackIDSorted{j,e}.');


%% ===== ALIGN SUBJECTS =====

[alignedData, alignment] = ...
    alignVMFComponents( ...
        freqAlignedData, ...
        referenceSubjectID);


%% ===== CHECK ALIGNMENT =====

testSubjectIdx = 2;
testEar = 1;
before = squeeze( ...
    alignment.meanAngleBefore(testSubjectIdx,:,testEar));

after = squeeze( ...
    alignment.meanAngleAfter(testSubjectIdx,:,testEar));

figure;

plot(fixedData.frequencies, before, ...
    'DisplayName', 'Before alignment');

hold on;

plot(fixedData.frequencies, after, ...
    'DisplayName', 'After alignment');

grid on;
xlabel('Frequency (Hz)');
ylabel('Mean angular distance (deg)');
legend;

title('vMF component alignment');
%  test for specific freq
[~, testFreqIdx] = max(before - after);

fprintf('Test frequency: %.1f Hz\n', ...
    fixedData.frequencies(testFreqIdx));

fprintf('Before: %.2f deg\n', before(testFreqIdx));
fprintf('After:  %.2f deg\n', after(testFreqIdx));

%% ===== VISUAL CHECK OF ALIGNMENT =====

referenceSubjectID = alignment.referenceSubjectID;
testSubjectID = fixedData.subjectIDs(2);
testEar = 1;   % 1 = left, 2 = right

refIdx = find(fixedData.subjectIDs == referenceSubjectID, 1);
testIdx = find(fixedData.subjectIDs == testSubjectID, 1);

% Find frequency where alignment improved the most
before = squeeze(alignment.meanAngleBefore(testIdx,:,testEar));
after  = squeeze(alignment.meanAngleAfter(testIdx,:,testEar));

[~, testFreqIdx] = max(before - after);

fprintf('Frequency: %.1f Hz\n', fixedData.frequencies(testFreqIdx));
fprintf('Before alignment: %.2f deg\n', before(testFreqIdx));
fprintf('After alignment:  %.2f deg\n', after(testFreqIdx));

% Models
refModel = freqAlignedData.allModels{ ...
    refIdx,testFreqIdx,testEar};

modelBefore = freqAlignedData.allModels{ ...
    testIdx,testFreqIdx,testEar};

modelAfter = alignedData.allModels{ ...
    testIdx,testFreqIdx,testEar};

K = refModel.K;

% Same color = same component index
componentColors = hsv(K);

% Unit sphere
[xs, ys, zs] = sphere(50);

figure('Color','w');
t = tiledlayout(1,2, 'TileSpacing','compact');

modelsToPlot = {modelBefore, modelAfter};
titles = {
    sprintf('Before alignment | %.1f°', before(testFreqIdx))
    sprintf('After alignment | %.1f°', after(testFreqIdx))
};

for p = 1:2

    ax = nexttile(t);
    hold(ax, 'on');

    surf(ax, xs, ys, zs, ...
        'FaceColor', [0.9 0.9 0.9], ...
        'FaceAlpha', 0.08, ...
        'EdgeAlpha', 0.08);

    currentModel = modelsToPlot{p};

    for k = 1:K

        c = componentColors(k,:);

        % Reference subject: circle
        plot3(ax, ...
            refModel.mu(k,1), ...
            refModel.mu(k,2), ...
            refModel.mu(k,3), ...
            'o', ...
            'MarkerSize', 9, ...
            'MarkerFaceColor', c, ...
            'MarkerEdgeColor', c);

        % Second subject: cross
        plot3(ax, ...
            currentModel.mu(k,1), ...
            currentModel.mu(k,2), ...
            currentModel.mu(k,3), ...
            'x', ...
            'MarkerSize', 11, ...
            'LineWidth', 2, ...
            'Color', c);

        % Connect corresponding components
        plot3(ax, ...
            [refModel.mu(k,1), currentModel.mu(k,1)], ...
            [refModel.mu(k,2), currentModel.mu(k,2)], ...
            [refModel.mu(k,3), currentModel.mu(k,3)], ...
            '-', ...
            'Color', c);

        % Component number
        text(ax, ...
            refModel.mu(k,1), ...
            refModel.mu(k,2), ...
            refModel.mu(k,3), ...
            sprintf(' %d', k));

    end

    axis(ax, 'equal');
    axis(ax, [-1 1 -1 1 -1 1]);

    xlabel(ax, 'x');
    ylabel(ax, 'y');
    zlabel(ax, 'z');

    grid(ax, 'on');
    view(ax, 35, 20);

    title(ax, titles{p});

end

sgtitle(t, sprintf( ...
    'Subject %d (o) vs Subject %d (x) | %.1f Hz | Ear %d', ...
    referenceSubjectID, ...
    testSubjectID, ...
    fixedData.frequencies(testFreqIdx), ...
    testEar));


%% ===== ONE SUBJECT: CHANGE ACROSS FREQUENCY =====

subjectID = 1;
analysisEar = 1;

s = find(alignedData.subjectIDs == subjectID, 1);

assert(~isempty(s), 'Subject not found.');

nFreq = numel(alignedData.frequencies);

meanChangeDeg = nan(nFreq,1);

for j = 2:nFreq

    prevModel = alignedData.allModels{s,j-1,analysisEar};
    currModel = alignedData.allModels{s,j,analysisEar};

    prevTracks = freqAlignment.trackIDSorted{j-1,analysisEar};
    currTracks = freqAlignment.trackIDSorted{j,analysisEar};

    % Tracks existing at both frequencies
    [~, prevIdx, currIdx] = intersect( ...
        prevTracks, currTracks, 'stable');

    if isempty(prevIdx)
        continue;
    end

    dots = sum( ...
        prevModel.mu(prevIdx,:) .* ...
        currModel.mu(currIdx,:), ...
        2);

    dots = max(-1, min(1, dots));

    angles = acosd(dots);

    meanChangeDeg(j) = mean(angles);

end

smoothChange = movmedian(meanChangeDeg, 25, 'omitnan');

figure('Color','w');

plot(alignedData.frequencies, meanChangeDeg, ...
    'LineWidth',0.5);

hold on;

plot(alignedData.frequencies, smoothChange, ...
    'LineWidth',2);

grid on;

xlabel('Frequency (Hz)');
ylabel('Mean angular change (deg)');

legend('Adjacent frequency bins', ...
       'Moving median', ...
       'Location','best');

title(sprintf( ...
    'vMF direction change across frequency | Subject %d | Ear %d', ...
    subjectID, analysisEar));

%% ===== LONGEST vMF TRAJECTORIES =====

subjectID = 1;
analysisEar = 1;
nTracksToShow = 5;

s = find(alignedData.subjectIDs == subjectID, 1);

assert(~isempty(s), 'Subject not found.');

nFreq = numel(alignedData.frequencies);
nTracks = freqAlignment.nTracks(analysisEar);

% ===== Count how long each track exists =====

trackLength = zeros(nTracks,1);

for j = 1:nFreq

    tracks = ...
        freqAlignment.trackIDSorted{j,analysisEar};

    trackLength(tracks) = ...
        trackLength(tracks) + 1;

end

% Longest tracks
[~, order] = sort(trackLength, 'descend');

selectedTracks = ...
    order(1:min(nTracksToShow,numel(order)));

fprintf('Longest tracks:\n');

for i = 1:numel(selectedTracks)

    tID = selectedTracks(i);

    fprintf( ...
        'Track %d: %d frequency bins\n', ...
        tID, trackLength(tID));

end

% ===== Extract trajectories =====

azTrack = nan(nFreq, numel(selectedTracks));
elTrack = nan(nFreq, numel(selectedTracks));

for j = 1:nFreq

    model = alignedData.allModels{ ...
        s,j,analysisEar};

    tracks = ...
        freqAlignment.trackIDSorted{j,analysisEar};

    for q = 1:numel(selectedTracks)

        tID = selectedTracks(q);

        k = find(tracks == tID, 1);

        if isempty(k)
            continue;
        end

        mu = model.mu(k,:);

        [az, el, ~] = cart2sph( ...
            mu(1), mu(2), mu(3));

        azTrack(j,q) = az;
        elTrack(j,q) = el;

    end
end

% Avoid artificial jumps at -180 / +180 deg
for q = 1:numel(selectedTracks)

    valid = ~isnan(azTrack(:,q));

    azTrack(valid,q) = ...
        unwrap(azTrack(valid,q));

end

azTrack = rad2deg(azTrack);
elTrack = rad2deg(elTrack);

% ===== Plot =====

figure('Color','w');

t = tiledlayout(2,1, ...
    'TileSpacing','compact');

% Azimuth
ax1 = nexttile(t);
hold(ax1,'on');

for q = 1:numel(selectedTracks)

    plot(ax1, ...
        alignedData.frequencies, ...
        azTrack(:,q), ...
        'LineWidth',1.5, ...
        'DisplayName', ...
        sprintf('Track %d',selectedTracks(q)));

end

grid(ax1,'on');

xlabel(ax1,'Frequency (Hz)');
ylabel(ax1,'Azimuth (deg)');
title(ax1,'Azimuth trajectories');
legend(ax1,'Location','best');

% Elevation
ax2 = nexttile(t);
hold(ax2,'on');

for q = 1:numel(selectedTracks)

    plot(ax2, ...
        alignedData.frequencies, ...
        elTrack(:,q), ...
        'LineWidth',1.5, ...
        'DisplayName', ...
        sprintf('Track %d',selectedTracks(q)));

end

grid(ax2,'on');

xlabel(ax2,'Frequency (Hz)');
ylabel(ax2,'Elevation (deg)');
title(ax2,'Elevation trajectories');
legend(ax2,'Location','best');

sgtitle(t, sprintf( ...
    'Longest vMF trajectories | Subject %d | Ear %d', ...
    subjectID, analysisEar));

%% ===== PCA ACROSS FREQUENCY: ONE SUBJECT Reconstructed HRTF===== 

subjectID = 1;
analysisEar = 1;

s = find(fixedData.subjectIDs == subjectID, 1);
assert(~isempty(s), 'Subject not found.');

nFreq = numel(fixedData.frequencies);
nDirs = size(fixedData.dirs,1);

X = zeros(nFreq, nDirs);

% ===== Build one spatial vMF map for every frequency =====

for j = 1:nFreq

    model = fixedData.allModels{s,j,analysisEar};

    pRec = reconstructVMFMixturePDF( ...
        fixedData.dirs, model);

    % Convert spatial distribution to dB
    mapDB = 20*log10(pRec + 1e-12);

    % Remove overall level:
    % PCA will describe spatial shape changes
    mapDB = mapDB - mean(mapDB);

    X(j,:) = mapDB;

end

% ===== PCA =====

[coeff, score, latent, ~, explained] = pca(X);

fprintf('\nPCA across frequency:\n');
fprintf('PC1: %.2f %%\n', explained(1));
fprintf('PC2: %.2f %%\n', explained(2));
fprintf('PC1 + PC2: %.2f %%\n', ...
    explained(1) + explained(2));

% ===== Visualization =====

figure('Color','w');

scatter( ...
    score(:,1), ...
    score(:,2), ...
    22, ...
    fixedData.frequencies, ...
    'filled');

grid on;

xlabel(sprintf('PC1 (%.1f%%)', explained(1)));
ylabel(sprintf('PC2 (%.1f%%)', explained(2)));

cb = colorbar;
ylabel(cb,'Frequency (Hz)');

title(sprintf( ...
    'PCA of vMF spatial patterns | Subject %d | Ear %d', ...
    subjectID, analysisEar));

colormap turbo;

%% PCA between subjects need more subjects 
freqHz = 5000;
analysisEar = 1;

[~, j] = min(abs( ...
    alignedData.frequencies - freqHz));

nSubjects = numel(alignedData.subjectIDs);

K = alignedData.allModels{1,j,analysisEar}.K;

X = zeros(nSubjects, 3*K);

for s = 1:nSubjects

    model = alignedData.allModels{s,j,analysisEar};

    assert(model.K == K);

    X(s,:) = reshape(model.mu.', 1, []);

end

[coeff, score, latent, ~, explained] = pca(X);

figure;
scatter(score(:,1), score(:,2), 40, 'filled');

xlabel(sprintf('PC1 %.1f%%', explained(1)));
ylabel(sprintf('PC2 %.1f%%', explained(2)));
grid on;

title(sprintf( ...
    'PCA of vMF directions | %.1f Hz | Ear %d', ...
    alignedData.frequencies(j), analysisEar));

%% ===== t-SNE ACROSS FREQUENCY =====

Y = tsne(X, ...
    'NumDimensions',2, ...
    'Standardize',true);

figure('Color','w');

scatter( ...
    Y(:,1), ...
    Y(:,2), ...
    22, ...
    fixedData.frequencies, ...
    'filled');

grid on;

xlabel('t-SNE 1');
ylabel('t-SNE 2');

cb = colorbar;
ylabel(cb,'Frequency (Hz)');

title(sprintf( ...
    't-SNE of vMF spatial patterns | Subject %d | Ear %d', ...
    subjectID, analysisEar));

colormap turbo;



%%
function model = fitWeightedVMFMixtureOnGrid(X, w, K, params)
    w = max(w(:), 0);
    if sum(w) <= eps
        error('Pesi nulli nel fitting vMF.');
    end
    w = w / sum(w);

    N = size(X,1);
    if size(X,2) ~= 3
        error('X deve essere [N x 3].');
    end

    [mu, pi_k, kappa] = initVMFPeaks(X, w, K, params);

    llPrev = -inf;
    llHist = nan(params.emMaxIter,1);

    for iter = 1:params.emMaxIter
        logProb = zeros(N, K);
        for k = 1:K
            dots = X * mu(k,:).';
            logProb(:,k) = log(max(pi_k(k), realmin)) + ...
                           logCvmf3(kappa(k)) + ...
                           kappa(k) * dots;
        end

        logDen = logsumexp(logProb, 2);
        resp = exp(logProb - logDen);
        wr = resp .* w;
        Nk = sum(wr, 1);

        ll = sum(w .* logDen);
        llHist(iter) = ll;

        pi_k = max(Nk(:), params.minComponentWeight);
        pi_k = pi_k / sum(pi_k);

        for k = 1:K
            if Nk(k) < params.minComponentWeight
                [mu(k,:), pi_k(k), kappa(k)] = reinitOneComponent(X, w, mu, idxExcluding(K,k), params);
                continue;
            end

            R = wr(:,k).' * X;
            Rn = norm(R);

            if Rn <= 1e-12
                [mu(k,:), pi_k(k), kappa(k)] = reinitOneComponent(X, w, mu, idxExcluding(K,k), params);
                continue;
            end

            mu(k,:) = R / Rn;
            Rbar = min(max(Rn / Nk(k), 0), 0.999999);
            kappa(k) = estimateKappaFromRbar(Rbar, params.maxKappa);
            kappa(k) = min(max(kappa(k), params.minKappa), params.maxKappa);
        end

        % Re-normalize after possible component reinitialization ++++++++++
        pi_k = pi_k / sum(pi_k);
    
        [~, ord] = sort(pi_k(:), 'descend');
        pi_k = pi_k(ord);
        mu = mu(ord,:);
        kappa = kappa(ord);

        if iter > 1
            if abs(ll - llPrev) < params.emTol * max(1, abs(llPrev))
                llHist = llHist(1:iter);
                break;
            end
        end
        llPrev = ll;
    end

    model = struct();
    model.pi = pi_k(:);
    model.mu = mu;
    model.kappa = kappa(:);
    model.numIter = numel(llHist);
    model.llHist = llHist(:);
    model.finalObjective = llHist(end);
end

function [mu, pi_k, kappa] = initVMFPeaks(X, w, K, params)
    N = size(X,1);
    [~, ord] = sort(w(:), 'descend');

    chosen = zeros(0,1);
    minSepRad = deg2rad(params.initMinSepDeg);

    for ii = 1:numel(ord)
        idx = ord(ii);
        xi = X(idx,:);

        if isempty(chosen)
            chosen(end+1,1) = idx; %#ok<AGROW>
        else
            ok = true;
            for jj = 1:numel(chosen)
                dp = max(-1, min(1, dot(xi, X(chosen(jj),:))));
                ang = acos(dp);
                if ang < minSepRad
                    ok = false;
                    break;
                end
            end
            if ok
                chosen(end+1,1) = idx; %#ok<AGROW>
            end
        end

        if numel(chosen) >= K
            break;
        end
    end

    while numel(chosen) < K
        if isempty(chosen)
            [~, idx] = max(w);
        else
            simMax = -inf(N,1);
            for c = 1:numel(chosen)
                simMax = max(simMax, X * X(chosen(c),:).');
            end
            score = w .* (1 - simMax);
            [~, idx] = max(score);
        end
        chosen(end+1,1) = idx; %#ok<AGROW>
    end

    mu = X(chosen(1:K), :);
    kappa = params.initKappa * ones(K,1);

    sim = X * mu.';
    [~, labels] = max(sim, [], 2);

    pi_k = zeros(K,1);
    for k = 1:K
        pi_k(k) = sum(w(labels == k));
        if pi_k(k) <= 0
            pi_k(k) = params.minComponentWeight;
        end
    end
    pi_k = pi_k / sum(pi_k);

    for k = 1:K
        wk = w .* (labels == k);
        Nk = sum(wk);
        if Nk <= params.minComponentWeight
            continue;
        end
        R = wk.' * X;
        Rn = norm(R);
        if Rn > 0
            mu(k,:) = R / Rn;
            Rbar = min(max(Rn / Nk, 0), 0.999999);
            kappa(k) = estimateKappaFromRbar(Rbar, params.maxKappa);
        end
    end
end

function [mu_k, pi_k, kappa_k] = reinitOneComponent(X, w, muAll, activeIdx, params)
    N = size(X,1);

    if isempty(activeIdx)
        [~, idx] = max(w);
    else
        simMax = -inf(N,1);
        for j = activeIdx
            simMax = max(simMax, X * muAll(j,:).');
        end
        score = w .* (1 - simMax);
        [~, idx] = max(score);
    end

    mu_k = X(idx,:);
    pi_k = max(params.minComponentWeight, 1/size(muAll,1));
    kappa_k = min(max(params.initKappa, params.minKappa), params.maxKappa);

    minSepRad = deg2rad(params.reinitMinSepDeg);
    for trial = 1:8
        if isempty(activeIdx)
            break;
        end

        good = true;
        for j = activeIdx
            dp = max(-1, min(1, dot(mu_k, muAll(j,:))));
            ang = acos(dp);
            if ang < minSepRad
                good = false;
                break;
            end
        end

        if good
            break;
        end

        v = randn(1,3);
        v = v / norm(v);
        mu_k = mu_k + 0.15 * v;
        mu_k = mu_k / norm(mu_k);
    end
end

function idx = idxExcluding(K, k0)
    idx = setdiff(1:K, k0);
end


function pRec = reconstructVMFMixturePDF(X, model)
    K = numel(model.pi);
    N = size(X,1);

    logMix = -inf(N, K);
    for k = 1:K
        dots = X * model.mu(k,:).';
        logMix(:,k) = log(max(model.pi(k), realmin)) + ...
                      logCvmf3(model.kappa(k)) + ...
                      model.kappa(k) * dots;
    end

    logDen = logsumexp(logMix, 2);
    pRec = exp(logDen);
    pRec = max(pRec, 0);

    if sum(pRec) <= eps
        pRec = ones(size(pRec)) / numel(pRec);
    else
        pRec = pRec / sum(pRec);
    end
end



function kappa = estimateKappaFromRbar(Rbar, maxKappa)
    Rbar = min(max(Rbar, 0), 0.999999);

    if Rbar < 1e-8
        kappa = 0;
        return;
    end

    if Rbar < 0.53
        kappa = 2*Rbar + Rbar^3 + 5*Rbar^5/6;
    elseif Rbar < 0.85
        kappa = -0.4 + 1.39*Rbar + 0.43/(1 - Rbar);
    else
        kappa = 1 / max(Rbar^3 - 4*Rbar^2 + 3*Rbar, 1e-8);
    end

    kappa = min(max(kappa, 1e-8), maxKappa);

    for it = 1:10
        A = A3ofKappa(kappa);
        dA = dA3ofKappa(kappa);
        step = (A - Rbar) / max(dA, 1e-12);
        kappaNew = kappa - step;
        kappaNew = min(max(kappaNew, 0), maxKappa);

        if abs(kappaNew - kappa) < 1e-8 * max(1, kappa)
            kappa = kappaNew;
            break;
        end
        kappa = kappaNew;
    end
end



function A = A3ofKappa(kappa)
    if kappa < 1e-6
        A = kappa / 3;
        return;
    end

    if kappa < 50
        A = coth(kappa) - 1 / kappa;
    else
        A = 1 - 1 / kappa;
    end
end

function dA = dA3ofKappa(kappa)
    if kappa < 1e-6
        dA = 1/3;
        return;
    end

    if kappa < 50
        dA = -csch(kappa)^2 + 1 / (kappa^2);
    else
        dA = 1 / (kappa^2);
    end
end

function val = logCvmf3(kappa)
    if kappa < 1e-8
        val = -log(4*pi);
        return;
    end

    if kappa < 50
        val = log(kappa) - log(4*pi) - log(sinh(kappa));
    else
        val = log(kappa) - log(4*pi) - (kappa - log(2));
    end
end

function val = logsumexp(A, dim)
    if nargin < 2
        dim = 1;
    end
    Amax = max(A, [], dim);
    val = Amax + log(sum(exp(A - Amax), dim));
end
%for NN
function model = canonicalizeVMFModel(model)
    % Canonical ordering to build a deterministic flattened feature vector.
    %
    % Primary key:
    %   score = pi * (1 + log1p(kappa))
    % Secondary keys:
    %   azimuth, elevation of the mean direction

    mu = model.mu;
    [az, el, ~] = cart2sph(mu(:,1), mu(:,2), mu(:,3));
    score = model.pi(:) .* (1 + log1p(model.kappa(:)));

    T = table(score(:), az(:), el(:), (1:numel(score)).', 'VariableNames', {'score','az','el','idx'});

    T = sortrows(T, {'score','az','el'}, {'descend','ascend','ascend'});
    ord = T.idx;

    model.pi = model.pi(ord);
    model.mu = model.mu(ord,:);
    model.kappa = model.kappa(ord);
end

%test
function result = selectVMF_K(X, M, K_list, params)

    M = max(M(:), 0);
    scale = sum(M);

    if scale <= eps
        error('Input magnitude M is zero.');
    end

    pTrue = M / scale;
    MdB = 20*log10(M + 1e-8);
    N = numel(M);

    bestBIC = inf;

    for K = K_list

        % Fit vMF mixture
        model = fitWeightedVMFMixtureOnGrid(X, pTrue, K, params);

        % Temporary reconstruction for BIC selection
        pRec = reconstructVMFMixturePDF(X, model);
        Mrec = scale * pRec;

        residualDB = MdB - 20*log10(Mrec + 1e-8);
        rmseDB = sqrt(mean(residualDB.^2));

        % BIC-based K selection
        RSS = sum(residualDB.^2);
        BIC = N*log(RSS/N) + (4*K-1)*log(N);

        if BIC < bestBIC

            bestBIC = BIC;

            result.Kbest = K;
            result.scale = scale;
            result.rmseDB = rmseDB;

            % Store only the necessary vMF parameters
            result.modelBest.mu = model.mu;
            result.modelBest.kappa = model.kappa;
            result.modelBest.pi = model.pi;

        end
    end
end


function visualize_vMF_HRTF(dataDir, datasetFile, subjectID, freqIdx, ear)

    % Load model
    D = load(datasetFile);

    s = find(D.subjectIDs == subjectID, 1);

    assert(~isempty(s), 'Subject not found.');

    assert(freqIdx >= 1 && freqIdx <= numel(D.freqBins), ...
        'Invalid frequency index.');

    if strcmpi(string(ear), "L")
        e = 1;

    elseif strcmpi(string(ear), "R")
        e = 2;

    else
        e = ear;  % 1 = left, 2 = right
    end

    assert(isscalar(e) && any(e == [1 2]), 'Invalid ear.');

    model = D.allModels{s, freqIdx, e};

    dirs = D.dirs;

    % Original HRTF: SOFA -> FFT -> SH -> spatial map
    sofa = SOFAload(fullfile(dataDir, ...
        sprintf('pp%d_HRIRs_measured.sofa', subjectID)));

    Y = real_sh_matrix(D.L, ...
        deg2rad(sofa.SourcePosition(:,1)), ...
        deg2rad(sofa.SourcePosition(:,2)));

    h = squeeze(sofa.Data.IR(:,e,:));

    H = fft(h, D.Nfft, 2);

    coeff = Y \ H(:,D.freqBins(freqIdx));

    [az, el, ~] = cart2sph(dirs(:,1), dirs(:,2), dirs(:,3));

    Y_grid = real_sh_matrix(D.L, az, el);

    M_orig = abs(Y_grid * coeff);

    % Reconstructed HRTF
    M_rec = model.scale * reconstructVMFMixturePDF(dirs, model);

    % Plot
    tri = convhull(dirs);

    limits = [min([M_orig; M_rec]), max([M_orig; M_rec])];

    fig = figure('Color', 'w', 'Position', [100 100 1100 480]);

    t = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');

    maps = {M_orig, M_rec};

    titles = {'Original HRTF', ...
        sprintf('vMF reconstruction (K = %d)', model.K)};

    for p = 1:2

        ax = nexttile(t);

        trisurf(tri, ...
            dirs(:,1), ...
            dirs(:,2), ...
            dirs(:,3), ...
            maps{p}, ...
            'Parent', ax, ...
            'FaceColor', 'interp', ...
            'EdgeColor', 'none');

        axis(ax, 'equal', 'off');

        view(ax, 35, 20);

        shading(ax, 'interp');

        clim(ax, limits);

        colorbar(ax);

        title(ax, titles{p});

    end

    colormap(fig, turbo);

    sgtitle(t, sprintf( ...
        'Subject %d | Ear %d | %.0f Hz | RMSE %.2f dB', ...
        subjectID, ...
        e, ...
        D.frequencies(freqIdx), ...
        model.rmseDB));

end


function [alignedData, alignment] = alignVMFComponents(fixedData, referenceSubjectID)

    %align between subjects for each frequency and ear

    alignedData = fixedData;

    allModels = fixedData.allModels;
    subjectIDs = fixedData.subjectIDs;

    refIdx = find(subjectIDs == referenceSubjectID, 1);
    assert(~isempty(refIdx), 'Reference subject not found.');

    [nSubjects, nFreq, nEars] = size(allModels);

    alignment.referenceSubjectID = referenceSubjectID;
    alignment.permutation = cell(nSubjects, nFreq, nEars);

    alignment.meanAngleBefore = zeros(nSubjects, nFreq, nEars);
    alignment.meanAngleAfter  = zeros(nSubjects, nFreq, nEars);

    for j = 1:nFreq
        for e = 1:nEars

            refModel = allModels{refIdx,j,e};
            K = refModel.K;

            for s = 1:nSubjects

                model = allModels{s,j,e};

                assert(model.K == K, ...
                    'K mismatch between subjects at frequency %d, ear %d.', ...
                    j, e);

                if s == refIdx
                    alignment.permutation{s,j,e} = (1:K).';
                    continue;
                end

                % Before alignment

                angleBefore = acosd(max(-1, min(1, ...
                    sum(refModel.mu .* model.mu, 2))));

                alignment.meanAngleBefore(s,j,e) = mean(angleBefore);

                % Cost matrix: angular distance between every pair of mu

                cost = acosd(max(-1, min(1, ...
                    model.mu * refModel.mu.')));

                % Optimal one-to-one assignment
                pairs = matchpairs(cost, 1e6);

                % ord(k) = component in model corresponding to
                % reference component k
                ord = zeros(K,1);
                ord(pairs(:,2)) = pairs(:,1);

                % Reorder model

                model.mu = model.mu(ord,:);
                model.kappa = model.kappa(ord);
                model.pi = model.pi(ord);

                alignedData.allModels{s,j,e} = model;

                alignment.permutation{s,j,e} = ord;

                % After alignment

                angleAfter = acosd(max(-1, min(1, ...
                    sum(refModel.mu .* model.mu, 2))));

                alignment.meanAngleAfter(s,j,e) = mean(angleAfter);

            end
        end
    end
end

function freqAlignment = ...
    alignVMFAcrossFrequency(fixedData, referenceSubjectID)

    % Track vMF components across frequency using the reference subject.
    %
    % Different K across frequencies is allowed:
    % matched component      -> keeps same track ID
    % new component          -> gets new track ID
    % disappeared component  -> track ends

    refIdx = find( ...
        fixedData.subjectIDs == referenceSubjectID, 1);

    assert(~isempty(refIdx), ...
        'Reference subject not found.');

    [~, nFreq, nEars] = size(fixedData.allModels);

    freqAlignment.trackID = cell(nFreq, nEars);
    freqAlignment.matchAngleDeg = cell(nFreq, nEars);
    freqAlignment.parentComponent = cell(nFreq, nEars);

    freqAlignment.numBirths = zeros(nFreq, nEars);
    freqAlignment.numDeaths = zeros(nFreq, nEars);

    freqAlignment.meanMatchAngle = nan(nFreq, nEars);
    freqAlignment.maxMatchAngle  = nan(nFreq, nEars);

    freqAlignment.referenceSubjectID = referenceSubjectID;

    for e = 1:nEars

        % ===== FIRST FREQUENCY =====

        model0 = fixedData.allModels{refIdx,1,e};

        K0 = model0.K;

        % First frequency initializes the tracks
        freqAlignment.trackID{1,e} = (1:K0).';

        freqAlignment.matchAngleDeg{1,e} = nan(K0,1);
        freqAlignment.parentComponent{1,e} = nan(K0,1);

        nextTrackID = K0 + 1;

        % ===== FOLLOW FREQUENCIES =====

        for j = 2:nFreq

            prevModel = fixedData.allModels{refIdx,j-1,e};
            currModel = fixedData.allModels{refIdx,j,e};

            Kprev = prevModel.K;
            Kcurr = currModel.K;

            prevTrackID = ...
                freqAlignment.trackID{j-1,e};

            % Angular cost matrix

            dots = prevModel.mu * currModel.mu.';
            dots = max(-1, min(1, dots));

            cost = acosd(dots);

            % Optimal one-to-one matching.
            % Large unmatched cost forces as many matches as possible.
            pairs = matchpairs(cost, 1e6);

            % pairs(:,1) = previous component
            % pairs(:,2) = current component

            currTrackID = nan(Kcurr,1);
            matchAngles = nan(Kcurr,1);
            parentComponent = nan(Kcurr,1);

            % Continue existing tracks

            for p = 1:size(pairs,1)

                prevIdx = pairs(p,1);
                currIdx = pairs(p,2);

                currTrackID(currIdx) = ...
                    prevTrackID(prevIdx);

                matchAngles(currIdx) = ...
                    cost(prevIdx,currIdx);

                parentComponent(currIdx) = prevIdx;

            end

            % New components = births

            newComponents = find(isnan(currTrackID));

            for k = newComponents.'

                currTrackID(k) = nextTrackID;

                nextTrackID = nextTrackID + 1;

            end

            % Count births / deaths

            matchedPrev = pairs(:,1);
            matchedCurr = pairs(:,2);

            freqAlignment.numBirths(j,e) = ...
                Kcurr - numel(matchedCurr);

            freqAlignment.numDeaths(j,e) = ...
                Kprev - numel(matchedPrev);

            % Store

            freqAlignment.trackID{j,e} = ...
                currTrackID;

            freqAlignment.matchAngleDeg{j,e} = ...
                matchAngles;

            freqAlignment.parentComponent{j,e} = ...
                parentComponent;

            validAngles = matchAngles(~isnan(matchAngles));

            if ~isempty(validAngles)

                freqAlignment.meanMatchAngle(j,e) = ...
                    mean(validAngles);

                freqAlignment.maxMatchAngle(j,e) = ...
                    max(validAngles);

            end

        end

        freqAlignment.nTracks(e) = nextTrackID - 1;

    end

end

function [freqAlignedData, freqAlignment] = applyFrequencyOrdering( ...
        fixedData, freqAlignment, referenceSubjectID)

    freqAlignedData = fixedData;

    refIdx = find( ...
        fixedData.subjectIDs == referenceSubjectID, 1);

    assert(~isempty(refIdx), ...
        'Reference subject not found.');

    [~, nFreq, nEars] = size(fixedData.allModels);

    freqAlignment.order = cell(nFreq, nEars);
    freqAlignment.trackIDSorted = cell(nFreq, nEars);

    for e = 1:nEars
        for j = 1:nFreq

            model = fixedData.allModels{refIdx,j,e};

            tracks = freqAlignment.trackID{j,e};

            % Sort components by global frequency track ID
            [tracksSorted, ord] = sort(tracks);

            % Keep all parameters of each vMF component together
            model.mu = model.mu(ord,:);
            model.kappa = model.kappa(ord);
            model.pi = model.pi(ord);

            freqAlignedData.allModels{refIdx,j,e} = model;

            % Keep information about the new ordering
            freqAlignment.order{j,e} = ord;
            freqAlignment.trackIDSorted{j,e} = tracksSorted;

        end
    end
end
