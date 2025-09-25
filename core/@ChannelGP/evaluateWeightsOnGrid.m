function u_query = evaluateWeightsOnGrid(obj, weights, xquery)
    % evaluateWeightsOnGrid(obj, weights, x1g, x2g, x3g)
    %
    % evaluate the weights tensor at specified query points on Cartesian
    % grid
    %
    % Input:
    %   weights     (obj.n_basis, 3, obj.n_k2, obj.n_k3,T) tensor of weightss
    %   X           (3,P)   matrix of query coordinates
    % Output:
    %   u_at_X      (3,P,T) array of velocity at query coordinates for each repeat
    arguments
        obj     (1,1)       GPChannelFlowCorrelation
        weights (:,3,:,:,:)   % n_spline,3,k2,n_k3 matrix of weightss
        xquery  (3,:)
    end
    P       = size(xquery,2);%number of data
    T       = size(weights,5);% number of repeats
    n_spline= obj.n_basis(1);
    assert(size(weights,1) == n_spline, 'size(weights,1) should match number of spline basis functions')
    assert(size(weights,3) == obj.n_k2, 'size(weights,3) should match length(obj.k2vec)')
    assert(size(weights,4) == obj.n_k3, 'size(weights,4) should match length(obj.k3vec)')

    %% evaluate on uniform grid 
    % (x1g,obj.r2vec,obj.r3vec)
    Phi         = obj.splinebasis(obj.x1vec); % P x n_spline
    ui_four     = pagemtimes(full(Phi), weights);
    ui_phys     = ifft(ifft(ui_four,[],4),[],3,'symmetric');
    ui_phys     = fftshift(fftshift(ui_phys,4),3);%
    ui_phys     = permute(ui_phys,[2 1 3 4 5]);% 3,x1,r2,r3,T
    % for some reason, orientation of r2 and r3 direction seems to be
    % flipped...

    %% interpolate, assuming periodicity
    dx2         = diff(obj.r2vec(1:2));
    dx3         = diff(obj.r3vec(1:2));
    r2_pad      = [obj.r2vec(1)+[-2 -1]*dx2, obj.r2vec, obj.r2vec(end)+[1 2]*dx2];
    r3_pad      = [obj.r3vec(1)+[-2 -1]*dx3, obj.r3vec, obj.r3vec(end)+[1 2]*dx3];
    ui_phys     = padarray(ui_phys, [0 0 2 2 0], 'circular', 'both');

    u_query     = zeros(3, P, T);
    for t = 1 : T
        for c = 1 : 3
            % not sure why r2 and r3 coordinate is flipped, but, swapping
            % sign seems to fix it!
            u_query(c,:,t) = interpn(...
                obj.x1vec, r2_pad, r3_pad, ...
                squeeze(ui_phys(c,:,:,:,t)), ...
                xquery(1,:), -xquery(2,:), -xquery(3,:), 'linear');
        end
    end
