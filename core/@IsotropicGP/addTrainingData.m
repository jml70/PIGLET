function addTrainingData(obj, pos, vel, acc, ind)
    % addTrainingData(xp, up, xq, uq)
    % adds training data to build a two point correlation function
    % 
    % correlation is built from all possible pairs of points 
    %   pos{m}(:,p)   and pos{n}(:,q) 
    % and their associated features
    %   vel{m}(:,p)   and vel{n}(:,q)
    %   acc{m}(:,p)   and acc{n}(:,q)
    % at times 
    %   obj.tau(m)     and obj.tau(n)
    % where
    %   p = 1..P(m)    and q=1..P(n)
    % 
    % Input:
    %   pos    (1,:)   cell
    %       3D spatial coordinates of P scattered data points
    %       contains (3,P(m)) double arrays of coordinates
    %   vel    (1,:)   cell
    %       3D velocity data sampled at each point p and lag m
    %           (obj.lags(m), xp_t{m}(:,p))
    %   acc    (1,:)   cell
    %       3D acceleration data sampled at each point q and lag n
    %           (obj.lags(n), xp_t{n}(:,j))
    arguments
        obj     (1,1)   IsotropicGP
        pos     (1,:)   cell
        vel     (1,:)   cell
        acc     (1,:)   cell
        ind     (1,:)   cell
    end
    M       = obj.featureDimension;
    
    % pos, vel and acc must be right size
    assert(size(pos,2) == obj.featureDimension, 'pos must be a cell vector [1,%d]', M);
    assert(size(vel,2) == obj.featureDimension, 'vel must be a cell vector [1,%d]', M);
    assert(size(acc,2) == obj.featureDimension, 'acc must be a cell vector [1,%d]', M);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),vel)), 'vel must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),acc)), 'acc must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),ind)), 'ind must be a cell array of 1 x P(m) vectors');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,pos)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,vel)), 'up_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,acc)), 'xq_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==1,ind)), 'xq_t must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), pos);
    for m = 1 : M
        assert(isequal(size(pos{m}), size(vel{m})), 'size(vel{%d}) must match size(pos{%d})', m, m);
        assert(isequal(size(pos{m}), size(acc{m})), 'size(acc{%d}) must match size(pos{%d})', m, m);
        assert(isequal(size(pos{m},2), size(ind{m},2)), 'size(ind{%d},2) must match size(pos{%d},2)', m, m);
    end

    %% add to variance estimate
    for m = 1 : M
        % exclude NaN data
        ok            = all(isfinite(vel{m}), 1) & all(isfinite(acc{m}), 1);
        obj.u_var_sum = obj.u_var_sum + sum(vel{m}(:, ok).^2, 'all')/3;
        obj.a_var_sum = obj.a_var_sum + sum(acc{m}(:, ok).^2, 'all')/3;
        obj.au_var_sum= obj.au_var_sum+ sum(vel{m}(:, ok).*acc{m}(:, ok), 'all')/3;
        obj.n_var_sum = obj.n_var_sum + nnz(ok);
    end

    %% evaluate all particle pairs from provided data in histogram
    r_edges             = obj.r_edges;
    n_r                 = obj.n_r;
    r_hist              = zeros(obj.n_r, obj.n_covar);
    r2_sum              = zeros(obj.n_r, obj.n_covar);
    DLL_sum             = zeros(obj.n_r, obj.n_covar);
    DNN_sum             = zeros(obj.n_r, obj.n_covar);
    SLL_sum             = zeros(obj.n_r, obj.n_covar);
    SNN_sum             = zeros(obj.n_r, obj.n_covar);
    
    done                = false(M,M);
    for m = 1 : M
        for n = 1 : M
            %% avoid duplicating effort
            if done(m,n)
                continue;
            end
            ip              = obj.pairmap(m,n);

            %% initialise local sum
            this_r_hist     = zeros(obj.n_r, 1);
            this_r2_sum     = zeros(obj.n_r, 1);
            this_DLL_sum    = zeros(obj.n_r, 1);
            this_DNN_sum    = zeros(obj.n_r, 1);
            this_SLL_sum    = zeros(obj.n_r, 1);
            this_SNN_sum    = zeros(obj.n_r, 1);

            %% accumulate in chunks to control memory usage
            maxpairs        = 5e3;
            prange          = 1 : P(m);
            chunksize       = ceil(maxpairs/P(n));
            n_chunks        = ceil(P(m) / chunksize);
            chunksize       = chunksize*ones(1,n_chunks);
            chunksize(end)  = P(m) - sum(chunksize(1:end-1));
            prange          = mat2cell(prange, 1, chunksize);

            parfor chunk = 1 : n_chunks
                %% exhaustively index all particle pairs
                [pp,qq]     = ndgrid(prange{chunk}, 1:P(n));
                pp          = pp(:);
                qq          = qq(:);
                % exclude the self contribution, since this
                % biases statistics due to Lagrangian correlation
                % and measurement noise
                ok          = (ind{m}(pp) ~= ind{n}(qq));% | (m==n);
                % exclude NaN and Inf data
                okpp        = all(isfinite(pos{m}(:,pp)),1) & all(isfinite(vel{m}(:,pp)),1) & all(isfinite(acc{m}(:,pp)), 1);
                okqq        = all(isfinite(pos{n}(:,qq)),1) & all(isfinite(vel{n}(:,qq)),1) & all(isfinite(acc{n}(:,qq)), 1);
                ok          = ok & okpp & okqq;
                % select only valid pairs
                pp          = pp(ok,1);
                qq          = qq(ok,1);
                n_pairs     = numel(pp);

                %% evaluate pairwise displacement
                % unit vector of displacement
                delta_pq    = pos{n}(:,qq) - pos{m}(:,pp);
                r2          = dot(delta_pq, delta_pq, 1);
                r           = sqrt(r2);
                rhat        = delta_pq ./ r;
                assert(all(r>0), 'expected no pairs to coincide');

                %% velocity sum and difference for each pair
                DeltaU      = vel{m}(:, pp) - vel{n}(:,qq);
                SigmaU      = vel{m}(:, pp) + vel{n}(:,qq);

                % project onto longitudinal and transverse components
                DLL         = dot(rhat, DeltaU, 1).^2;
                DNN         = 1/2*(dot(DeltaU, DeltaU, 1) - DLL);
                SLL         = dot(rhat, SigmaU, 1).^2;
                SNN         = 1/2*(dot(SigmaU, SigmaU, 1) - SLL);
                
                %% accumulate in histogram
                [r_hist_tau, ~, bin] = histcounts(r, r_edges);
                ok           = bin >= 1 & bin <= n_r;
                this_DLL_sum = this_DLL_sum + accumarray(bin(1,ok)', DLL(1,ok)', [n_r 1]);
                this_DNN_sum = this_DNN_sum + accumarray(bin(1,ok)', DNN(1,ok)', [n_r 1]);
                this_SLL_sum = this_SLL_sum + accumarray(bin(1,ok)', SLL(1,ok)', [n_r 1]);
                this_SNN_sum = this_SNN_sum + accumarray(bin(1,ok)', SNN(1,ok)', [n_r 1]);
                this_r2_sum  = this_r2_sum  + accumarray(bin(1,ok)',  r2(1,ok)', [n_r 1]);
                this_r_hist  = this_r_hist  + r_hist_tau(:);
            end

            DLL_sum(:,ip)    = DLL_sum(:,ip) + this_DLL_sum;
            DNN_sum(:,ip)    = DNN_sum(:,ip) + this_DNN_sum;
            SLL_sum(:,ip)    = SLL_sum(:,ip) + this_SLL_sum;
            SNN_sum(:,ip)    = SNN_sum(:,ip) + this_SNN_sum;
            r2_sum(:,ip)     =  r2_sum(:,ip) + this_r2_sum;
            r_hist(:,ip)     =  r_hist(:,ip) + this_r_hist;
        end
    end

    %% accumulate in object
    obj.r_hist  = obj.r_hist        + r_hist; %#ok<*PROPLC> 
    obj.r2_sum  = obj.r2_sum        + r2_sum;
    obj.DLL_sum = obj.DLL_sum       + DLL_sum;
    obj.DNN_sum = obj.DNN_sum       + DNN_sum;
    obj.SLL_sum = obj.SLL_sum       + SLL_sum;
    obj.SNN_sum = obj.SNN_sum       + SNN_sum;
end