% vMF-only -> fixed PCA magnitude reconstruction: 6-fold held-out evaluation.
% NO NEURAL ENCODERS, NO TRAINING, NO PCA REFITTING.
% For each ear/fold: 70 TRAIN subjects define saved PCA and selected bands;
% 10 VAL subjects select lambda; 16 TEST subjects are evaluated ONCE.
% R32 and R64 use the same vMF observations and the saved rank-specific bases.
% Per-subject NMSE is evaluated over 64 directions x 2049 FFT bins (LINEAR magnitude).
% If a selection MAT is missing, its train-only PC1 selector is rebuilt IN MEMORY.
% Nothing is saved unless cfg.saveGeneratedSelections = true.

clear; clc;

% Settings
cfg.rootDir = '/Users/one/Study/HRTF modeling /Matlab and datasets/hrtf-vmf-modeling';
cfg.folds = 1:6;
cfg.ears = 1:2;
cfg.rangeHz = [200 18000];
cfg.Mlist = [32 128];
cfg.lambdas = [0 0.01 0.03 0.1 0.3 1 3 10 30 100 300 1000];
cfg.r64ExtraPenalty = 20; % Penalize modes 33:64 more heavily (pre-fixed).
cfg.preferredSpacingHz = 200;  % Same as hrtf_select_frequencies.m.
cfg.saveGeneratedSelections = false;

cfg.dataDir = fullfile(fileparts(cfg.rootDir),'HUTUBS','HRIRs');
cfg.vmfFile = fullfile(cfg.rootDir,'resultsbackups','vmf_fixed_K=10_full.mat');
cfg.selectionDir = fullfile(cfg.rootDir,'results','vmf_fixed_frequency');

assert(isequal(cfg.Mlist,[32 128]),'This comparison uses M32 and M128.');
assert(all(ismember(cfg.folds,1:6)) && all(ismember(cfg.ears,1:2)) && ...
    cfg.r64ExtraPenalty>=1 && all(isfinite(cfg.lambdas)) && ...
    all(cfg.lambdas>=0) && any(cfg.lambdas==0), 'Invalid settings.');
assert(isfile(cfg.vmfFile) && isfolder(cfg.dataDir),'Missing vMF MAT or SOFA folder.');
assert(exist('SOFAload','file')~=0 && exist('real_sh_matrix','file')~=0 && ...
    exist('fibonacci_sphere','file')~=0, ...
    'Add SOFAload, real_sh_matrix and fibonacci_sphere to MATLAB path.');

% Preflight PCA bases: encoder checkpoints are NOT needed.
missing = {};
for ear=cfg.ears
    for fold=cfg.folds
        for rank=[32 64]
            f = pcaPath(cfg,fold,ear,rank);
            if ~isfile(f), missing{end+1}=f; end %#ok<SAGROW>
        end
    end
end
if ~isempty(missing)
    fprintf('Missing PCA files (%d):\n',numel(missing));
    for i=1:numel(missing),fprintf('  %s\n',missing{i});end
    error('Build R32/R64 PCA bases before running. TEST not opened.');
end

D = load(cfg.vmfFile,'allModels','subjectIDs','frequencies','freqBins','dirs');
subjectIDs = double(D.subjectIDs(:));
fitDirs = double(D.dirs);
assert(numel(subjectIDs)==96 && isequal(size(D.allModels),[96 2048 2]) && ...
    size(fitDirs,2)==3 && numel(D.frequencies)==2048, ...
    'Unexpected vMF dataset structure.');
[dirs64,az64,el64] = fibonacci_sphere(64);
Y64 = real_sh_matrix(16,az64,el64);
assert(isequal(size(Y64),[64 289]),'SH direction grid mismatch.');

% Row stores subject-wise test NMSE vectors, not only fold averages.
rows = struct('ear',{},'fold',{},'M',{},'rank',{},'lambda',{}, ...
    'val',{},'test',{},'obs',{},'unobs',{},'oracle',{},'subjectIDs',{});
seen = zeros(96,2);

% Per-fold validation-only hyperparameter selection, then held-out test
for ear=cfg.ears
    for fold=cfg.folds
        P = cell(1,2);
        for r=1:2
            rank = [32 64]; rank=rank(r);
            P{r} = load(pcaPath(cfg,fold,ear,rank),'basis','meanVec','meta');
        end
        p32=P{1}.meta; p64=P{2}.meta;
        tr=double(p32.trainIdx(:));
        va=double(p32.valIdx(:));
        te=double(p32.testIdx(:));
        assert(numel(tr)==70 && numel(va)==10 && numel(te)==16 && ...
            isempty(intersect(tr,va)) && isempty(intersect(tr,te)) && ...
            isempty(intersect(va,te)) && ...
            isequal(double(p64.trainIdx(:)),tr) && ...
            isequal(double(p64.valIdx(:)),va) && ...
            isequal(double(p64.testIdx(:)),te) && ...
            isequal(double(p32.subjectIDs(:)),subjectIDs) && ...
            isequal(double(p64.subjectIDs(:)),subjectIDs) && ...
            strcmp(char(p32.targetMode),'magnitude_linear_nmse') && ...
            strcmp(char(p64.targetMode),'magnitude_linear_nmse') && ...
            p32.latentDim==32 && p64.latentDim==64 && ...
            p32.fold==fold && p64.fold==fold && ...
            p32.ear==ear && p64.ear==ear && ...
            max(abs(double(p32.dirs64(:))-double(dirs64(:))))<1e-10 && ...
            max(abs(double(p64.dirs64(:))-double(dirs64(:))))<1e-10 && ...
            max(abs(double(p32.freqHz(:))-double(p64.freqHz(:))))<0.05 && ...
            abs(double(p32.dbFloor)-double(p64.dbFloor))<1e-12 && ...
            abs(double(p32.fs)-double(p64.fs))<1e-3, ...
            'Incompatible PCA bases or subject splits (fold%d ear%d).',fold,ear);
        for r=1:2
            B=double(P{r}.basis);
            rank=size(B,2);
            assert(isequal(size(B),[64*2049 rank]) && ...
                numel(P{r}.meanVec)==64*2049 && ...
                norm(B'*B-eye(rank),'fro')<1e-3, ...
                'Invalid or nonorthonormal PCA basis for R%d.',rank);
        end
        seen(te,ear)=seen(te,ear)+1;
        fprintf('\n========== Ear %d | Fold %d ==========\n',ear,fold);

        selections = loadOrBuildSelections(cfg,D,p32,fold,ear,tr,subjectIDs,dirs64);

        % Load VAL GT FIRST. All lambdas are chosen without loading TEST GT.
        gtVal = double(loadTargets(cfg.dataDir,subjectIDs,va,ear,Y64, ...
            p32.dbFloor,p32.fs));
        chosen = zeros(numel(cfg.Mlist),2);
        valScores = zeros(numel(cfg.Mlist),2);
        for a=1:numel(cfg.Mlist)
            sel=selections{a};
            vmfVal = buildObserved(D,va,ear,sel.vmfIdx,fitDirs,double(dirs64));
            obsRows = observedRows(sel.fftBins);
            for r=1:2
                rank=[32 64]; rank=rank(r);
                B=double(P{r}.basis); mu=double(P{r}.meanVec(:));
                BS=B(obsRows,:);
                G=BS'*BS;
                s=trace(G)/rank;
                assert(s>0 && isfinite(s),'Invalid Gram scaling.');
                Q=BS'*(vmfVal-mu(obsRows));
                oracleZ=B'*(gtVal-mu);
                oracleSSE=max(0,sum((gtVal-mu).^2,1)-sum(oracleZ.^2,1));
                E=sum(gtVal.^2,1);
                regularizer=eye(rank);
                if rank==64,regularizer(33:64,33:64)=cfg.r64ExtraPenalty*eye(32);end
                curve=zeros(numel(cfg.lambdas),1);
                for j=1:numel(cfg.lambdas)
                    alpha=cfg.lambdas(j)/s;
                    z=(regularizer+alpha*G)\(alpha*Q);
                    curve(j)=mean(100*(oracleSSE+sum((z-oracleZ).^2,1))./E);
                end
                [valScores(a,r),j]=min(curve);
                chosen(a,r)=cfg.lambdas(j);
                fprintf('  M%-3d R%-2d | VAL %.3f%% | lambda %g\n', ...
                    cfg.Mlist(a),rank,valScores(a,r),chosen(a,r));
            end
        end

        % All hyperparameters frozen. TEST GT is loaded only now.
        gtTest = double(loadTargets(cfg.dataDir,subjectIDs,te,ear,Y64, ...
            p32.dbFloor,p32.fs));
        fprintf('  HELD-OUT TEST (%d subjects):\n',numel(te));
        for a=1:numel(cfg.Mlist)
            sel=selections{a};
            vmfTest=buildObserved(D,te,ear,sel.vmfIdx,fitDirs,double(dirs64));
            obsRows=observedRows(sel.fftBins);
            obsGT=gtTest(obsRows,:);
            E=sum(gtTest.^2,1);
            Eobs=sum(obsGT.^2,1);
            Eother=E-Eobs;
            assert(all(E>0) && all(Eobs>0) && all(Eother>0));
            for r=1:2
                rank=[32 64]; rank=rank(r);
                B=double(P{r}.basis); mu=double(P{r}.meanVec(:));
                BS=B(obsRows,:); G=BS'*BS;
                s=trace(G)/rank;
                Q=BS'*(vmfTest-mu(obsRows));
                regularizer=eye(rank);
                if rank==64,regularizer(33:64,33:64)=cfg.r64ExtraPenalty*eye(32);end
                alpha=chosen(a,r)/s;
                z=(regularizer+alpha*G)\(alpha*Q);
                oracleZ=B'*(gtTest-mu);
                oracleSSE=max(0,sum((gtTest-mu).^2,1)-sum(oracleZ.^2,1));
                fullSSE=max(0,oracleSSE+sum((z-oracleZ).^2,1));
                obsSSE=sum((mu(obsRows)+BS*z-obsGT).^2,1);
                otherSSE=max(0,fullSSE-obsSSE);
                testNmse=100*fullSSE./E;
                obsNmse=100*obsSSE./Eobs;
                unobsNmse=100*otherSSE./Eother;
                oracleNmse=100*oracleSSE./E;
                rows(end+1)=struct('ear',ear,'fold',fold, ...
                    'M',cfg.Mlist(a),'rank',rank,'lambda',chosen(a,r), ...
                    'val',valScores(a,r),'test',testNmse, ...
                    'obs',obsNmse,'unobs',unobsNmse, ...
                    'oracle',oracleNmse,'subjectIDs',subjectIDs(te).'); %#ok<SAGROW>
                fprintf('    M%-3d R%-2d | TEST %6.3f%% +/- %.3f%% | OBS %.3f%% | UNOBS %.3f%%\n', ...
                    cfg.Mlist(a),rank,mean(testNmse),std(testNmse), ...
                    mean(obsNmse),mean(unobsNmse));
            end
        end
        clear gtVal gtTest P
    end
end

% Summary: every subject held out exactly once per ear
for ear=cfg.ears
    assert(all(seen(:,ear)==1), ...
        'Some subjects appeared zero or multiple times in test for ear%d.',ear);
end
fprintf('\n================ HELD-OUT TEST SUMMARY ================\n');
for ear=cfg.ears
    fprintf('\nEar %d | 96 test subjects\n',ear);
    fprintf('%-5s %-5s %10s %10s %10s %10s %10s\n', ...
        'M','Rank','TEST NMSE','SD','OBS','UNOBS','ORACLE');
    for M=cfg.Mlist
        for rank=[32 64]
            selected=rows([rows.ear]==ear & [rows.M]==M & [rows.rank]==rank);
            assert(numel(selected)==6,'Expected six folds per variant.');
            score=[selected.test]; obs=[selected.obs]; other=[selected.unobs];
            oracle=[selected.oracle];
            assert(numel(score)==96,'Incomplete test subjects for variant.');
            fprintf('%-5d %-5d %9.3f%% %9.3f%% %9.3f%% %9.3f%% %9.3f%%\n', ...
                M,rank,mean(score),std(score),mean(obs),mean(other),mean(oracle));
        end
    end
end
fprintf('\nBOTH EARS: 192 ear-observations, 96 people (ears not independent).\n');
for M=cfg.Mlist
    for rank=[32 64]
        selected=rows([rows.M]==M & [rows.rank]==rank);
        score=[selected.test];
        fprintf('  M%-3d R%-2d | TEST %.3f%% +/- %.3f%% | N=%d\n', ...
            M,rank,mean(score),std(score),numel(score));
    end
end
fprintf('\nLambda chosen on VALIDATION within each fold; TEST was not used for tuning.\n');
fprintf('No neural encoder checkpoints, network training, PCA fitting or plots.\n');
fprintf('Comparison across methods after viewing TEST is exploratory; avoid retuning on TEST.\n');

%% Functions
function f=pcaPath(c,fold,ear,rank)
    f=fullfile(c.rootDir,'results',sprintf('magnitude_linear_nmse_pca_basis_R%d',rank), ...
        sprintf('fold_%d_ear_%d.mat',fold,ear));
end

function obsRows=observedRows(fftBins)
    fftBins=double(fftBins(:));
    obsRows=reshape(bsxfun(@plus,(fftBins.'-1)*64,(1:64).'),[],1);
end

function choices=loadOrBuildSelections(cfg,D,meta,fold,ear,tr,subjectIDs,dirs64)
    files=cell(numel(cfg.Mlist),1);
    have=true(numel(cfg.Mlist),1);
    for a=1:numel(cfg.Mlist)
        M=cfg.Mlist(a);
        files{a}=fullfile(cfg.selectionDir, ...
            sprintf('frequency_%g_%g_M%d_fold%d_ear%d.mat', ...
            cfg.rangeHz(1),cfg.rangeHz(2),M,fold,ear));
        have(a)=isfile(files{a});
    end
    choices=cell(numel(cfg.Mlist),1);
    if all(have)
        for a=1:numel(cfg.Mlist)
            T=load(files{a},'selection');
            assert(isfield(T,'selection'),'Invalid selection MAT: %s',files{a});
            s=T.selection;
            verifySelection(s,cfg,D,meta,fold,ear,tr,subjectIDs);
            assert(s.M==cfg.Mlist(a),'Saved selection has wrong M.');
            choices{a}=s;
        end
        fprintf('  Using saved train-only frequency selections.\n');
        return;
    end
    fprintf(['  Missing frequency selection(s). Building train-only PC1 choices ', ...
        'in memory for M32/M128...\n']);
    % Match original hrtf_select_frequencies.m order: M32 -> M64 -> M128.
    candidates=find(double(D.frequencies(:))>=cfg.rangeHz(1) & ...
        double(D.frequencies(:))<=cfg.rangeHz(2));
    vmfHz=double(D.frequencies(:));
    freq=vmfHz(candidates);
    nF=numel(candidates);
    assert(nF>=128,'Not enough candidate frequencies.');
    X=zeros(numel(tr),64,nF,'single');
    for j=1:nF
        for i=1:numel(tr)
            values=selectorMap(D.allModels{tr(i),candidates(j),ear},dirs64);
            X(i,:,j)=single(values(:).');
        end
        if mod(j,400)==0 || j==nF
            fprintf('    PC1 maps %d/%d frequencies\n',j,nF);
        end
    end
    X=double(X);
    centered=X-mean(X,1);
    R=reshape(permute(centered,[1 3 2]),[],64);
    C=R'*R;
    C=(C+C')/2;
    [V,L]=eig(C,'vector');
    [~,iPC]=max(real(L));
    pc=reshape(R*V(:,iPC),numel(tr),nF);
    priority=var(pc,0,1).';
    assert(all(isfinite(priority)) && any(priority>0),'Invalid PC1 scores.');
    [~,order]=sort(priority,'descend');
    fftStep=median(diff(double(meta.freqHz(:))));
    preferredGap=max(1,ceil(cfg.preferredSpacingHz/fftStep-1e-10));
    previousIdx=[];
    allM=[32 64 128];
    if cfg.saveGeneratedSelections && ~isfolder(cfg.selectionDir)
        mkdir(cfg.selectionDir);
    end
    for j=1:numel(allM)
        M=allM(j);
        [found,seeds]=ismember(previousIdx,candidates);
        assert(all(found),'Invalid nesting seed indices.');
        maxGap=min(preferredGap,max(1,floor(0.82*(nF-1)/(M-1))));
        [chosen,gap]=coverageChoice(freq,priority,order,cfg.rangeHz,M,maxGap,seeds);
        vIdx=candidates(sort(chosen));
        freqHz=vmfHz(vIdx);
        fftBins=vIdx+1;
        s=struct('fold',fold,'ear',ear,'M',M,'rangeHz',cfg.rangeHz, ...
            'vmfIdx',vIdx(:),'fftBins',fftBins(:),'freqHz',freqHz(:), ...
            'trainIdx',tr(:),'trainSubjectIDs',subjectIDs(tr), ...
            'spacingBins',gap,'source','train-only PC1 (on-demand)', ...
            'coverageCells',M/2);
        verifySelection(s,cfg,D,meta,fold,ear,tr,subjectIDs);
        previousIdx=vIdx(:);
        where=find(cfg.Mlist==M,1);
        if ~isempty(where)
            choices{where}=s;
            if cfg.saveGeneratedSelections
                selection=s; %#ok<NASGU>
                save(files{where},'selection');
            end
        end
    end
    fprintf('  Generated train-only frequency selections (no neural training).\n');
end

function verifySelection(s,cfg,D,meta,fold,ear,tr,subjectIDs)
    idx=double(s.vmfIdx(:)); bins=double(s.fftBins(:));
    hz=double(s.freqHz(:)); src=double(D.frequencies(:));
    out=double(meta.freqHz(:)); M=s.M;
    assert(s.fold==fold && s.ear==ear && ...
        isequal(double(s.rangeHz(:)),double(cfg.rangeHz(:))) && ...
        isequal(double(s.trainIdx(:)),double(tr(:))) && ...
        isequal(double(s.trainSubjectIDs(:)),double(subjectIDs(tr))) && ...
        numel(idx)==M && numel(bins)==M && numel(unique(idx))==M && ...
        all(idx>=1 & idx<=numel(src)) && all(idx==round(idx)) && ...
        all(bins>=2 & bins<=numel(out)) && all(bins==round(bins)) && ...
        numel(unique(bins))==M && ...
        isequal(bins,idx+1) && ...
        max(abs(src(idx)-hz))<0.05 && ...
        max(abs(out(bins)-hz))<0.05, ...
        'Frequency selection mismatch fold%d ear%d M%d.',fold,ear,M);
end

function [chosen,gapUsed]=coverageChoice(freq,priority,order,rangeHz,M,maxGap,seeds)
    nF=numel(freq);
    nCells=M/2;
    edges=linspace(rangeHz(1),rangeHz(2),nCells+1);
    cellID=min(nCells,max(1,floor((freq-rangeHz(1))/ ...
        ((rangeHz(2)-rangeHz(1))/nCells))+1));
    assert(all(accumarray(cellID,1,[nCells 1])>0),'Empty coverage cells.');
    score=(double(priority(:))-min(priority))/max(max(priority)-min(priority),eps);
    chosen=[]; gapUsed=0;
    for gap=maxGap:-1:1
        [test,ok]=chooseAtGap(freq,score,order,cellID,edges,M,gap,seeds);
        if ok,chosen=test;gapUsed=gap;return;end
    end
    error('Failed to select %d frequencies.',M);
end

function [chosen,ok]=chooseAtGap(freq,score,order,cellID,edges,M,gap,seeds)
    nF=numel(freq);
    nCells=numel(edges)-1;
    chosen=seeds(:);
    ok=false;
    if numel(unique(seeds))~=numel(seeds) || any(diff(sort(seeds))<gap)
        return;
    end
    available=true(nF,1);
    for j=1:numel(seeds)
        k=seeds(j);
        available(max(1,k-gap+1):min(nF,k+gap-1))=false;
    end
    covered=false(nCells,1);
    if ~isempty(seeds),covered(unique(cellID(seeds)))=true;end
    while any(~covered)
        missing=find(~covered);
        counts=zeros(numel(missing),1);
        for a=1:numel(missing)
            counts(a)=sum(available & cellID==missing(a));
        end
        if any(counts==0),return;end
        [~,a]=min(counts);
        c=missing(a);
        candidates=find(available & cellID==c);
        mid=(edges(c)+edges(c+1))/2;
        halfWidth=(edges(c+1)-edges(c))/2;
        merits=score(candidates)-0.07*abs(freq(candidates)-mid)/halfWidth;
        [~,ix]=max(merits);
        k=candidates(ix);
        chosen(end+1,1)=k; %#ok<AGROW>
        covered(c)=true;
        available(max(1,k-gap+1):min(nF,k+gap-1))=false;
    end
    for j=1:numel(order)
        if numel(chosen)==M,break;end
        k=order(j);
        if available(k)
            chosen(end+1,1)=k; %#ok<AGROW>
            available(max(1,k-gap+1):min(nF,k+gap-1))=false;
        end
    end
    ok=numel(chosen)==M && all(accumarray(cellID(chosen),1,[nCells 1])>=1);
end

function values=selectorMap(vm,dirs)
    % Train-only PC1 frequency scoring uses the SAME convention as the
    % original hrtf_select_frequencies.m selector (not correction scaling).
    assert(~isempty(vm),'Missing K10 vMF mixture.');
    p=double(vm.pi(:)); k=double(vm.kappa(:));
    centers=double(vm.mu); amp=double(vm.scale);
    assert(numel(p)==10 && isequal(size(centers),[10 3]) && ...
        all(p>=0) && all(k>=0) && isfinite(amp));
    v=(dirs*centers').*k.'-logSphereZ(k).';
    values=amp*(exp(v)*p);
    assert(isequal(size(values),[64 1]) && all(isfinite(values)));
end

function z=logSphereZ(k)
    k=double(k(:));z=zeros(size(k));
    a=k<1e-3; b=k>=1e-3 & k<20; c=k>=20;
    t=k(a);z(a)=log(4*pi)+log1p(t.^2/6+t.^4/120);
    t=k(b);z(b)=log(4*pi)+log(sinh(t)./t);
    t=k(c);z(c)=log(2*pi)+t-log(t)+log1p(-exp(-2*t));
end

function A=loadTargets(dataDir,subjectIDs,ids,ear,Y64,floorMag,fs)
    A=zeros(64*2049,numel(ids),'single');
    lastPos=[]; Ym=[];
    for i=1:numel(ids)
        sid=subjectIDs(ids(i));
        f=fullfile(dataDir,sprintf('pp%d_HRIRs_measured.sofa',sid));
        if ~isfile(f),f=fullfile(dataDir,sprintf('pp%03d_HRIRs_measured.sofa',sid));end
        assert(isfile(f),'Missing SOFA pp%d.',sid);
        sofa=SOFAload(f);
        assert(abs(double(sofa.Data.SamplingRate)-double(fs))<1e-3, ...
            'Sample rate mismatch at pp%d.',sid);
        pos=double(sofa.SourcePosition(:,1:2));
        if ~isequal(pos,lastPos)
            Ym=real_sh_matrix(16,deg2rad(pos(:,1)),deg2rad(pos(:,2)));
            lastPos=pos;
        end
        h=squeeze(sofa.Data.IR(:,ear,:));
        H=fft(double(h),4096,2);
        sh=Ym\H(:,1:2049);
        mag=max(abs(Y64*sh),floorMag);
        assert(isequal(size(mag),[64 2049]) && all(isfinite(mag(:))));
        A(:,i)=single(mag(:));
    end
end

function y=buildObserved(D,ids,ear,vmfIdx,fitDirs,dirs64)
    M=numel(vmfIdx);N=numel(ids);
    y=zeros(64*M,N);
    for i=1:N
        for m=1:M
            vm=D.allModels{ids(i),vmfIdx(m),ear};
            block=(m-1)*64+(1:64);
            y(block,i)=vmfMagnitude64(vm,fitDirs,dirs64);
        end
    end
end

function y=vmfMagnitude64(vm,fitDirs,dirs64)
    % EXACT original normalization: model.scale / sum over FITTING directions.
    assert(~isempty(vm),'Missing fitted vMF model.');
    p=double(vm.pi(:).'); k=double(vm.kappa(:).');
    centers=double(vm.mu); scale=double(vm.scale);
    K=numel(k);
    assert(K==10 && isequal(size(centers),[K 3]) && ...
        all(p>=0) && all(k>=0) && isfinite(scale));
    logC=-log(4*pi)*ones(1,K);
    ok=k>=1e-8;
    logSinh=k(ok)-log(2)+log1p(-exp(-2*k(ok)));
    logC(ok)=log(k(ok))-log(4*pi)-logSinh;
    w=log(max(p,realmin))+logC;
    Vfit=exp(bsxfun(@plus,(fitDirs*centers.').*k,w));
    V64=exp(bsxfun(@plus,(dirs64*centers.').*k,w));
    normFit=sum(Vfit(:));
    assert(isfinite(normFit) && normFit>0,'Invalid vMF fitting normalizer.');
    y=scale*sum(V64,2)/normFit;
    assert(isequal(size(y),[64 1]) && all(isfinite(y(:))));
end
