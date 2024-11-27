function ui_grid = evaluateFeatureOnGrid(obj, feature, x1g, x2g, x3g)
    % evaluateFeatureOnGrid(obj, feature, x1g, x2g, x3g)
    %
    % evaluate the feature tensor at specified query points on Cartesian
    % grid
    %
    % Input:
    %   feature     (obj.n_basis, 3, obj.n_k2, obj.n_k3) tensor of features
    %   x1g         (1,:)   x1 coordinate of Cartesian grid
    %   x2g         (1,:)   x2 coordinate of Cartesian grid
    %   x3g         (1,:)   x3 coordinate of Cartesian grid
    % Output:
    %   u_grid      (3,:,:,:) array of velocity on Cartesian grid
    arguments
        obj     (1,1)       GPChannelFlowCorrelation
        feature (:,3,:,:)   % n_spline,3,k2,n_k3 matrix of features
        x1g     (1,:)       % x1 coordinate of Cartesian grid
        x2g     (1,:)       % x2 coordinate of Cartesian grid
        x3g     (1,:)       % x3 coordinate of Cartesian grid
    end
    P       = size(X,2);%number of data
    n_spline= obj.n_basis(1);
    assert(size(feature,1) == n_spline, 'size(feature,1) should match number of spline basis functions')
    assert(size(feature,3) == obj.n_k2, 'size(feature,3) should match length(obj.k2vec)')
    assert(size(feature,4) == obj.n_k3, 'size(feature,4) should match length(obj.k3vec)')

    n_x1        = length(x1g);
    n_x2        = length(x2g);
    n_x3        = length(x3g);

    error('do not use this')

    %% evaluate on uniform grid 
    % (x1g,obj.r2vec,obj.r3vec)
    Phi         = obj.splinebasis(x1g); % P x n_spline
    ui_four     = pagemtimes(full(Phi), feature);
    ui_phys     = ifft(ifft(ui_four,[],4),[],3,'symmetric');
    ui_phys     = fftshift(fftshift(ui_phys,4),3);
    ui_phys     = permute(ui_phys,[3 4 1 2]);% r2,r3,x1,3

    %% interpolate, assuming periodicity
    dx2         = diff(r2vec(1:2));
    dx3         = diff(r3vec(1:2));
    r2_pad      = [obj.r2vec(1)+[-2 -1]*dx2, obj.r2vec, obj.r2vec(end)+[1 2]*dx2];
    r3_pad      = [obj.r3vec(1)+[-2 -1]*dx3, obj.r3vec, obj.r3vec(end)+[1 2]*dx3];
    
    L2          = obj.domain(2);
    L3          = obj.domain(3);
    x2g         = mod(x2g + L2/2, L2) - L2/2;
    x3g         = mod(x3g + L3/2, L3) - L3/2;
    ui_phys_pad = padarray(ui_phys, [2 2 0 0], 'circular', 'both');

    ui_grid     = zeros(n_x2,n_x3,n_x1,3);
    for ix = 1 : n_x1
        for c = 1 : 3
            ui_grid(:,:,ix,c) = interpn(r2_pad,r3_pad,ui_phys_pad(:,:,ix,c),x2g,x3g,'spline');
        end
    end
    % permute back (3,n_x1,n_x2,n_x3)
    ui_grid     = permute(ui_grid, [4 3 1 2]);

