function makeknots(obj)
    k               = obj.splineorder+1;

    obj.knots       = cell(1,4);
    % knot break points corresponds to x1' and x1 vector
    obj.knots{1}    = augknt(sort([obj.xwall, obj.x1prime]),k);
    obj.knots{2}    = augknt(sort([obj.xwall, obj.x1vec  ]),k);
    % for periodic dimensions x2 and x3, choose suitable knots
    % corresponding to 
    L2              = 2*pi/obj.k2vec(2);
    L3              = 2*pi/obj.k3vec(2);
    n_k2            = length(obj.k2vec);
    n_k3            = length(obj.k2vec);
    dx2             = L2 / n_k2;
    dx3             = L3 / n_k3;
    x2brk           = linspace(-L2/2,L2/2,n_k2+1);%[-L2/2, (-(n_k2-1)/2 : (n_k2-1)/2)*dx2, L2/2];
    x3brk           = linspace(-L3/2,L3/2,n_k3+1);%[-L3/2, (-(n_k3-1)/2 : (n_k3-1)/2)*dx3, L3/2];
    obj.knots{3}    = augknt(x2brk, k);
    obj.knots{4}    = augknt(x3brk, k);

    %% number of spline basis functions
    obj.n_knots     = cellfun(@(x) length(x), obj.knots);
    obj.n_basis     = obj.n_knots - k; 
    obj.basisDimension=4;
    